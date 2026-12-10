import os
os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")

import argparse
import contextlib
import json
import time
import warnings

warnings.filterwarnings("ignore")

import gymnasium as gym
import numpy as np
import pandas as pd
import stable_baselines3
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from base_common import (FROZEN, NORM_KWARGS, RESULTS, TRAIN_EPISODE_DAYS, TURNOVER_PENALTY, full_metrics, run_episode,
                         split_dates, time_split_dataset)
from custom_portfolio_env import CustomPortfolioEnv, N_FEATURES, N_STOCKS
from orthogonal_macro import (ALPHA_SCALE, BASE_OBS, MACRO, N_MARKET, OBS_DIM, TARGET_STEP,
                              HierarchicalTargetWrapper, MacroRegimeObsWrapper, OrthogonalMacroPolicy,
                              market_features_for)
from train_baselines import METRICS, TAGS, CheckpointValidator, ValidationCallback
import train_orthogonal_macro_ppo as step1
from factored_ppo import FactoredPPO
from data_features import load_price_frame, wide

OUT = os.path.join(RESULTS, "noise_reduced_ppo")
K = N_FEATURES                                   # 9 tilts, one per stock feature
KAPPA = 1.0 / 3.0
LOG_STD = -2.0
BASE = dict(step1.PPO_KWARGS)                    # share-split PPO: n_steps 252, batch 64, 8 epochs, lr 1e-4, gamma 0.99, ...
TRAIN_NOISE = dict(gamma=0.95, n_steps=252, batch_size=252)
VARIANTS = {
    "factor_tilt": dict(factor=True, n_envs=1, steps=500_000, eval_freq=2_500, ppo={}),
    "gamma_paths": dict(factor=False, n_envs=8, steps=2_000_000, eval_freq=20_000, ppo=TRAIN_NOISE),
    "full": dict(factor=True, n_envs=8, steps=2_000_000, eval_freq=20_000, ppo=TRAIN_NOISE),
    "full_hedge": dict(factor=True, n_envs=8, steps=2_000_000, eval_freq=20_000, ppo=TRAIN_NOISE, hedge=True),
}
LABELS = {"factor_tilt": "FactorTilt-PPO (correction 1)",
          "gamma_paths": "OrthogonalMacro-PPO, gamma 0.95 + 8 paths (2 + 3)",
          "full": "NoiseReduced-PPO (1 + 2 + 3)", "full_hedge": "NoiseReduced-PPO + beta hedge (1 + 2 + 3 + 4)"}


# ---------------------------------------------------------------------------------------------- action
def standardise(features):
    """(N, 9) features of the decision day -> z-scored across the stocks, clipped to [-3, 3]."""
    x = np.asarray(features, np.float64)
    sd = x.std(0)
    z = (x - x.mean(0)) / np.where(sd > 0, sd, 1.0)
    return np.clip(z, -3.0, 3.0)


class FactorTiltWrapper(HierarchicalTargetWrapper):
    """Correction 1, factor-tilt action: [a_0, z_1..z_9] in [-1, 1]^10 -> alpha = sigmoid(4 a_0), p = softmax(KAPPA *
    xhat z), target [1 - alpha, alpha p]; then the daily step (1.35 / N per stock, 0.05 for cash) and the training
    turnover cost."""

    def __init__(self, env, step=TARGET_STEP, extra_turnover_penalty=0.0):
        super().__init__(env, step, extra_turnover_penalty)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1 + K,), np.float32)

    def target_weights(self, action):
        a = np.clip(np.asarray(action, np.float64).reshape(-1), -1.0, 1.0)
        alpha = 1.0 / (1.0 + np.exp(-ALPHA_SCALE * a[0]))
        x = standardise(self.env.unwrapped._obs()[:N_MARKET].reshape(N_STOCKS, N_FEATURES))
        s = KAPPA * x @ a[1:]
        e = np.exp(s - s.max())
        return np.concatenate([[1.0 - alpha], alpha * e / e.sum()])


def stock_betas(ds):
    """(rows of ds, N): each stock's beta to the equal-weight index of the N stocks, from the daily close-to-close
    returns of the 252 days up to the decision close (at least 126 days; 1.0 before that)."""
    C = wide(load_price_frame(), "close", list(ds["tickers"]))
    r = C.pct_change()
    idx = r.mean(1)
    var = idx.rolling(252, min_periods=126).var()
    B = np.column_stack([(r[c].rolling(252, min_periods=126).cov(idx) / var).to_numpy() for c in C.columns])
    B = np.where(np.isfinite(B), B, 1.0)
    row = {int(d.strftime("%Y%m%d")): i for i, d in enumerate(C.index)}
    return B[[row[int(d)] for d in ds["dates"]]]


def hedge_inputs(ds):
    """(betas, m): m = mean equal-weight holding-period return over the training decisions of this dataset."""
    lo, hi = ds["split_index"][("ppo_base", "train")]
    m = float((ds["price_relatives"][lo:hi + 1, 1:].mean(1) - 1.0).mean())
    return stock_betas(ds), m


class BetaHedgeWrapper(gym.Wrapper):
    """Correction 4: info["market_noise"] = n_t = beta_P (f_t - m) for FactoredPPO; the reward is unchanged."""

    def __init__(self, env, betas, first_row, m):
        super().__init__(env)
        self.betas, self.first_row, self.m = betas, int(first_row), float(m)

    def step(self, action):
        base = self.env.unwrapped
        obs, reward, terminated, truncated, info = self.env.step(action)
        t = base.step_idx - 1                                             # the decision just settled
        f = float(base.price_relatives[t][1:].mean() - 1.0)            # the fill-to-fill period of the reward
        w = np.asarray(info["weights"], np.float64)[1:]
        b = self.betas[self.first_row + t]
        info["market_noise"] = float(w @ b) * (f - self.m)
        info["raw_reward"] = float(reward)
        return obs, reward, terminated, truncated, info


def make_env(split, ds, market, train=False, factor=True, hedge=None):
    env = CustomPortfolioEnv(block="ppo_base", split=split, dataset=ds, execution=FROZEN["execution"],
                             fee=FROZEN["fee"], turnover_penalty=TURNOVER_PENALTY,
                             max_stock_weight=FROZEN["max_stock_weight"],
                             episode_length=TRAIN_EPISODE_DAYS if train else None, random_start=train)
    cls = FactorTiltWrapper if factor else HierarchicalTargetWrapper
    env = cls(env, TARGET_STEP, step1.EXTRA_TURNOVER_PENALTY if train else 0.0)
    first = ds["split_index"][("ppo_base", split)][0]
    if train and hedge is not None:
        env = BetaHedgeWrapper(env, hedge[0], first, hedge[1])
    return MacroRegimeObsWrapper(env, market, ds["split_index"][("ppo_base", split)][0])


# ---------------------------------------------------------------------------------------------- policy
class FactorTiltExtractor(nn.Module):
    """Actor: share head (6 -> 16 -> 1, mu_alpha) and tilt head (6 -> 16 -> 9, mu_z), both on the 6 market and account
    inputs. Critic: MLP [128, 128] on all inputs."""

    def __init__(self, features_dim=OBS_DIM):
        super().__init__()
        assert features_dim == OBS_DIM
        self.latent_dim_pi, self.latent_dim_vf = 1 + K, 128
        self.macro = nn.Sequential(nn.Linear(len(MACRO), 16), nn.Tanh(), nn.Linear(16, 1))
        self.tilt = nn.Sequential(nn.Linear(len(MACRO), 16), nn.Tanh(), nn.Linear(16, K))
        self.critic = nn.Sequential(nn.Linear(features_dim, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh())

    def forward_actor(self, f):
        m = f[:, BASE_OBS:OBS_DIM]
        return torch.cat([self.macro(m), self.tilt(m)], -1)

    def forward_critic(self, f):
        return self.critic(f)

    def forward(self, f):
        return self.forward_actor(f), self.forward_critic(f)


class FactorTiltPolicy(ActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        kwargs["share_features_extractor"] = False
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self):
        self.mlp_extractor = FactorTiltExtractor(self.features_dim)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net = nn.Identity()
        for layer in (self.mlp_extractor.macro[-1], self.mlp_extractor.tilt[-1]):    # start near alpha 0.5, z 0
            nn.init.orthogonal_(layer.weight, gain=0.01)
            nn.init.zeros_(layer.bias)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


def policy_class(variant):
    return FactorTiltPolicy if VARIANTS[variant]["factor"] else OrthogonalMacroPolicy


def ppo_kwargs(variant):
    return dict(BASE, **VARIANTS[variant]["ppo"], policy_kwargs=dict(log_std_init=LOG_STD))


# ---------------------------------------------------------------------------------------------- training
def folder(variant):
    return os.path.join(OUT, variant)


def train_one(variant, seed):
    torch.set_num_threads(1)
    v = VARIANTS[variant]
    out = folder(variant)
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    with open(os.path.join(out, "logs", f"seed{seed}.log"), "w") as f, contextlib.redirect_stdout(f):
        out_dir = os.path.join(out, f"seed{seed}")
        os.makedirs(out_dir, exist_ok=True)
        ds, cuts = time_split_dataset()
        market = market_features_for(ds)
        kw = ppo_kwargs(variant)
        hedge = hedge_inputs(ds) if v.get("hedge") else None
        train_venv = VecNormalize(DummyVecEnv([lambda: Monitor(make_env("train", ds, market, True, v["factor"], hedge))]
                                              * v["n_envs"]), gamma=kw["gamma"], **NORM_KWARGS)
        val_venv = VecNormalize(DummyVecEnv([lambda: make_env("val", ds, market, False, v["factor"])]),
                                training=False, **NORM_KWARGS)
        algo = FactoredPPO if v.get("hedge") else PPO
        model = algo(policy_class(variant), train_venv, seed=seed, device="cpu", verbose=0, **kw)
        actor = sum(p.numel() for n, p in model.policy.named_parameters()
                    if n.startswith(("mlp_extractor.macro", "mlp_extractor.tilt", "mlp_extractor.stock", "log_std")))
        config = dict(variant=variant, label=LABELS[variant], seed=seed, cut_dates=cuts, splits=split_dates(ds),
                      ppo=step1.jsonable(kw), n_envs=v["n_envs"], total_timesteps=v["steps"],
                      eval_freq=v["eval_freq"], factor_action=v["factor"], beta_hedge=bool(v.get("hedge")),
                      hedge_m=None if hedge is None else hedge[1], k=K, kappa=KAPPA, actor_parameters=actor,
                      stable_baselines3=stable_baselines3.__version__, torch=torch.__version__)
        with open(os.path.join(out_dir, "config.json"), "w") as g:
            json.dump(config, g, indent=1)
        print(f"{LABELS[variant]} seed {seed}: {v['steps']:,} steps, {v['n_envs']} environments, actor {actor}",
              flush=True)
        t0 = time.time()
        val = CheckpointValidator(train_venv, val_venv, out_dir, v["steps"])
        model.learn(total_timesteps=v["steps"], callback=ValidationCallback(val, v["eval_freq"]))
        minutes = (time.time() - t0) / 60
        if v.get("hedge"):
            kept, rkept = np.mean(model.variance_kept), np.mean(model.reward_variance_kept)
            print(f"split head: reward variance kept after the hedge {rkept:.1%}; advantage variance relative to the "
                  f"stock-share head's {kept:.1%} (means over updates)", flush=True)
            with open(os.path.join(out_dir, "config.json")) as g:
                c = json.load(g)
            c["split_advantage_variance_vs_share_head"] = float(kept)
            c["split_reward_variance_kept"] = float(rkept)
            with open(os.path.join(out_dir, "config.json"), "w") as g:
                json.dump(c, g, indent=1)
        print(f"done in {minutes:.1f} min", flush=True)
    return variant, seed, float(np.mean([r["sharpe_rf0"] for r in val.rows if r["checkpoint"]])), minutes


# ---------------------------------------------------------------------------------------------- scoring
def score(variant, seeds=(42, 100, 2024), ds=None, market=None):
    ds = ds if ds is not None else time_split_dataset()[0]
    market = market if market is not None else market_features_for(ds)
    factor = VARIANTS[variant]["factor"]
    per_seed, recs = [], []
    for seed in seeds:
        d = os.path.join(folder(variant), f"seed{seed}")
        if not os.path.exists(os.path.join(d, "ckpt_100.zip")):
            continue
        ms = []
        for tag in TAGS:
            venv = VecNormalize.load(os.path.join(d, f"vec_normalize_{tag}.pkl"),
                                     DummyVecEnv([lambda: make_env("val", ds, market, False, factor)]))
            venv.training, venv.norm_reward = False, False
            model = PPO.load(os.path.join(d, f"ckpt_{tag}.zip"), device="cpu",
                             custom_objects={"policy_class": policy_class(variant)})
            rec = run_episode(model, venv)
            ms.append(full_metrics(rec))
            recs.append(rec)
        per_seed.append((seed, {k: float(np.mean([m[k] for m in ms])) for k in METRICS}))
    return per_seed, recs


def checks():
    ds, _ = time_split_dataset()
    market = market_features_for(ds)
    env = make_env("val", ds, market)
    obs, _ = env.reset()
    w0 = env.env.target_weights(np.zeros(1 + K))
    assert np.allclose(w0[1:], 0.5 / N_STOCKS) and abs(w0.sum() - 1) < 1e-12          # z = 0: equal split
    for _ in range(30):
        obs, _, _, _, info = env.step(np.random.uniform(-1, 1, 1 + K))
    w = np.asarray(info["weights"])
    assert obs.shape == (OBS_DIM,) and abs(w.sum() - 1) < 1e-9 and w[1:].max() <= FROZEN["max_stock_weight"] + 1e-12
    return float(w[1:].max() * N_STOCKS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=list(VARIANTS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2024])
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    if not args.summary_only:
        print(f"check: largest stock weight after 30 random steps = {checks():.2f} / N", flush=True)
        for s in args.seeds:
            print(train_one(args.variant, s), flush=True)
    ds, _ = time_split_dataset()
    market = market_features_for(ds)
    rows = []
    for variant in VARIANTS:
        per_seed, _ = score(variant, args.seeds, ds, market)
        for s, m in per_seed:
            rows.append(dict(variant=variant, model=LABELS[variant], seed=s, **m))
    if not rows:
        return
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "summary.csv"), index=False, float_format="%.6f")
    cols = ["annualized_return_before_fees", "annualized_return", "annualized_volatility", "sharpe_rf0",
            "max_drawdown", "avg_daily_turnover", "avg_cash_weight"]
    pd.set_option("display.width", 220)
    p = split_dates(ds)["val"]
    print(f"period {p['first_decision']} to {p['last_decision']} ({p['days']} days)")
    print(t[["variant", "seed"] + cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(t.groupby("variant")[cols].agg(["mean", "std"]).T.to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
