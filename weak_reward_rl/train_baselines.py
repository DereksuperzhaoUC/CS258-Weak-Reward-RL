import os
os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")

import argparse
import contextlib
import copy
import json
import multiprocessing as mp
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import stable_baselines3
import torch
from stable_baselines3 import A2C, PPO, SAC, TD3
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from base_common import (EVAL_FREQ, FRACTIONS, FROZEN, NORM_KWARGS, RESULTS, TRAIN_EPISODE_DAYS, TURNOVER_PENALTY,
                         ValidationCallback, Validator, env_config, full_metrics, run_episode, run_policy,
                         split_dates, time_split_dataset)
from custom_portfolio_env import ENV_VERSION, N_ASSETS, N_STOCKS, CustomPortfolioEnv
from multihead_dqn import DEFAULTS as MHDQN_DEFAULTS, MultiHeadDQN
from residual_actions import INCREMENTS, RESIDUAL_STEP, step_vector, DiscreteResidualWrapper, ResidualPortfolioWrapper

SETUPS = {          # one setup, kept as a table because later models read its training penalty and scoring
    "static": dict(out=os.path.join(RESULTS, "baselines"), step_size=RESIDUAL_STEP, dqn_increment=0.5 / N_STOCKS,
                   extra_static=0.0025, extra_invested=0.0, label="residual actions",
                   summary="summary.csv", curves="curves.png", title="Baselines (residual actions)"),
}
CHECKPOINTS = {"090": 0.90, "095": 0.95}          # plus "100", the model at the end of training
NET = dict(net_arch=[128, 128])
OFF_POLICY = dict(buffer_size=100_000, learning_starts=1000, batch_size=256, tau=0.005, gamma=0.99, policy_kwargs=NET)
TD3_NOISE_SIGMA = 0.1
ALGOS = {   # longest jobs first
    "sac": dict(label="SAC", cls=SAC, ext=".zip", steps=150_000,
                kwargs=dict(OFF_POLICY, learning_rate=3e-4, ent_coef="auto")),
    "td3": dict(label="TD3", cls=TD3, ext=".zip", steps=150_000,
                kwargs=dict(OFF_POLICY, learning_rate=1e-4, policy_delay=2)),
    "ppo": dict(label="PPO", cls=PPO, ext=".zip", steps=500_000,
                kwargs=dict(learning_rate=1e-4, n_steps=252, batch_size=64, n_epochs=8, gamma=0.99, gae_lambda=0.95,
                            clip_range=0.1, ent_coef=0.01, max_grad_norm=0.5, policy_kwargs=NET)),
    "a2c": dict(label="A2C", cls=A2C, ext=".zip", steps=500_000,
                kwargs=dict(learning_rate=1e-4, n_steps=20, ent_coef=0.01, gamma=0.99, policy_kwargs=NET)),
    "mhdqn": dict(label="Multi-Head DQN", cls=MultiHeadDQN, ext=".pt", steps=150_000,
                  kwargs=dict(MHDQN_DEFAULTS, n_actions=len(INCREMENTS), index_actions=True)),
}
EQUAL = np.concatenate([[0.0], np.full(N_STOCKS, 1.0 / N_STOCKS)])
COLORS = {"PPO": "#257de0", "A2C": "#8e5bd0", "TD3": "#f47230", "SAC": "#00b894", "Multi-Head DQN": "#d64545",
          f"Equal weight (1/{N_STOCKS}, daily)": "#666666", f"Buy and hold (1/{N_STOCKS})": "#191919"}
METRICS = ["annualized_return_before_fees", "annualized_return", "fee_drag", "annualized_volatility", "sharpe_rf0",
           "sharpe_rf2pct", "max_drawdown", "calmar", "avg_daily_turnover", "avg_cash_weight", "cumulative_return"]
TAGS = ("090", "095", "100")


# ---------------------------------------------------------------------------------------------- environments
def make_env(split, ds, algo, setup, train=False):
    s = SETUPS[setup]
    env = CustomPortfolioEnv(block="ppo_base", split=split, dataset=ds, execution=FROZEN["execution"],
                             fee=FROZEN["fee"], turnover_penalty=TURNOVER_PENALTY,
                             max_stock_weight=FROZEN["max_stock_weight"],
                             episode_length=TRAIN_EPISODE_DAYS if train else None, random_start=train)
    pen = dict(extra_turnover_penalty=s["extra_static"] if train else 0.0,
               extra_penalty_invested=s["extra_invested"] if train else 0.0)
    if algo == "mhdqn":
        return DiscreteResidualWrapper(env, increment=s["dqn_increment"], **pen)
    return ResidualPortfolioWrapper(env, step_size=s["step_size"], **pen)


def make_venvs(ds, algo, gamma, setup):
    train_venv = VecNormalize(DummyVecEnv([lambda: Monitor(make_env("train", ds, algo, setup, train=True))]),
                              gamma=gamma, **NORM_KWARGS)
    val_venv = VecNormalize(DummyVecEnv([lambda: make_env("val", ds, algo, setup)]), training=False, **NORM_KWARGS)
    return train_venv, val_venv


class CheckpointValidator(Validator):
    """Validation every eval_freq steps (val_log.csv), plus snapshots at 90% and 95% of the steps and at the end
    (ckpt_090 / ckpt_095 / ckpt_100 with the VecNormalize statistics of that moment). No maximum is kept."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, save_best_second_half=False, **kwargs)
        self.at = {int(round(f * self.total)): tag for tag, f in CHECKPOINTS.items()}

    def step(self, model, num_timesteps, eval_freq):
        tag = self.at.get(num_timesteps)
        if tag:
            self.evaluate(model, num_timesteps, checkpoint=tag)
            self._save(model, f"ckpt_{tag}", f"vec_normalize_{tag}.pkl")
        elif num_timesteps % eval_freq == 0:
            self.evaluate(model, num_timesteps)

    def finish(self, model, num_timesteps):
        self.evaluate(model, num_timesteps, final=True, checkpoint="100")
        self._save(model, "ckpt_100", "vec_normalize_100.pkl")
        pd.DataFrame(self.rows).to_csv(os.path.join(self.out_dir, "val_log.csv"), index=False)


# ---------------------------------------------------------------------------------------------- training
def jsonable(x):
    return json.loads(json.dumps(x, default=lambda v: list(v) if isinstance(v, tuple) else str(v)))


def run_settings(algo, ds, eval_freq, setup):
    """Everything a run must share with an existing one to be reused (the static setup keeps its original keys)."""
    spec, s = ALGOS[algo], SETUPS[setup]
    increments = INCREMENTS
    out = dict(algorithm=algo, total_timesteps=spec["steps"], eval_freq=eval_freq, hyperparameters=spec["kwargs"],
               action_noise_sigma=TD3_NOISE_SIGMA if algo == "td3" else None,
               actions=("discrete residual increments " + str(list(increments))) if algo == "mhdqn"
               else f"residual, step size {s['step_size']}" + (
                   f" (cash), {step_vector(s['step_size'])[1]:.5f} per stock" if N_STOCKS != 27 else ""),
               extra_turnover_penalty_training=s["extra_static"], checkpoints=list(TAGS),
               vec_normalize=NORM_KWARGS, env=dict(env_config(ds), env_version=ENV_VERSION),
               split=dict(fractions=list(FRACTIONS), **split_dates(ds)))
    return jsonable(out)


def is_done(algo, seed, ds, eval_freq, setup):
    d = os.path.join(SETUPS[setup]["out"], algo, f"seed{seed}")
    ext = ALGOS[algo]["ext"]
    files = ["val_log.csv", "config.json"] + [f"ckpt_{t}{ext}" for t in TAGS] + [f"vec_normalize_{t}.pkl" for t in TAGS]
    if not all(os.path.exists(os.path.join(d, f)) for f in files):
        return False
    old = json.load(open(os.path.join(d, "config.json")))
    return all(old.get(k) == v for k, v in run_settings(algo, ds, eval_freq, setup).items())


def train_one(algo, seed, eval_freq, setup):
    torch.set_num_threads(1)
    root = SETUPS[setup]["out"]
    os.makedirs(os.path.join(root, "logs"), exist_ok=True)
    with open(os.path.join(root, "logs", f"{algo}_seed{seed}.log"), "w") as f, contextlib.redirect_stdout(f):
        spec = ALGOS[algo]
        out_dir = os.path.join(root, algo, f"seed{seed}")
        os.makedirs(out_dir, exist_ok=True)
        ds, cuts = time_split_dataset()
        train_venv, val_venv = make_venvs(ds, algo, spec["kwargs"]["gamma"], setup)
        config = dict(run_settings(algo, ds, eval_freq, setup), seed=seed, cut_dates=cuts,
                      stable_baselines3=stable_baselines3.__version__, torch=torch.__version__)
        with open(os.path.join(out_dir, "config.json"), "w") as g:
            json.dump(config, g, indent=1)
        print(f"{algo} seed {seed}: {spec['steps']:,} steps ({setup})", flush=True)
        t0 = time.time()
        v = CheckpointValidator(train_venv, val_venv, out_dir, spec["steps"], ext=spec["ext"])
        if algo == "mhdqn":
            MultiHeadDQN(train_venv, seed=seed, **spec["kwargs"]).learn(spec["steps"], v, eval_freq)
        else:
            extra = {}
            if algo == "td3":
                extra["action_noise"] = NormalActionNoise(np.zeros(N_ASSETS), TD3_NOISE_SIGMA * np.ones(N_ASSETS))
            model = spec["cls"]("MlpPolicy", train_venv, seed=seed, device="cpu", verbose=0,
                                **copy.deepcopy(spec["kwargs"]),        # SB3 writes into policy_kwargs
                                **extra)
            model.learn(total_timesteps=spec["steps"], callback=ValidationCallback(v, eval_freq))
        minutes = (time.time() - t0) / 60
        print(f"{algo} seed {seed}: done in {minutes:.1f} min", flush=True)
    last3 = [r["sharpe_rf0"] for r in v.rows if r["checkpoint"]]
    return algo, seed, float(np.mean(last3)), minutes


# ---------------------------------------------------------------------------------------------- evaluation
def evaluate_checkpoint(algo, seed_dir, tag, ds, setup):
    spec = ALGOS[algo]
    venv = VecNormalize.load(os.path.join(seed_dir, f"vec_normalize_{tag}.pkl"),
                             DummyVecEnv([lambda: make_env("val", ds, algo, setup)]))
    venv.training, venv.norm_reward = False, False                     # frozen training statistics
    path = os.path.join(seed_dir, f"ckpt_{tag}{spec['ext']}")
    model = spec["cls"].load(path) if algo == "mhdqn" else spec["cls"].load(path, device="cpu")
    return run_episode(model, venv)


def score_setup(algo, seeds, ds, setup, check):
    """Per seed: the mean metrics of the three last checkpoints, run on the validation period; also the runs."""
    root = SETUPS[setup]["out"]
    per_seed, recs = [], []
    for seed in seeds:
        d = os.path.join(root, algo, f"seed{seed}")
        if not os.path.exists(os.path.join(d, f"ckpt_100{ALGOS[algo]['ext']}")):
            continue
        log = pd.read_csv(os.path.join(d, "val_log.csv"), dtype={"checkpoint": str})
        ms = []
        for tag in TAGS:
            rec = evaluate_checkpoint(algo, d, tag, ds, setup)
            m = full_metrics(rec)
            logged = log.loc[log.checkpoint.fillna("").str.zfill(3) == tag, "sharpe_rf0"]
            if len(logged):
                check.append(abs(m["sharpe_rf0"] - logged.iloc[-1]))
            ms.append(m)
            recs.append(rec)
        per_seed.append((seed, {k: float(np.mean([m[k] for m in ms])) for k in METRICS}))
    return per_seed, recs


def summarise(seeds, setup):
    s = SETUPS[setup]
    ds, _ = time_split_dataset()
    rows, curves, check = [], {}, []

    def add(model, variant, per_seed, steps):
        for sd_, m in per_seed:
            rows.append({"model": model, "variant": variant, "seed": str(sd_), "train_steps": steps, **m})
        if per_seed:
            vals = [m for _, m in per_seed]
            rows.append({"model": model, "variant": variant, "seed": f"mean of {len(vals)}", "train_steps": steps,
                         **{k: float(np.mean([v[k] for v in vals])) for k in METRICS}})
            rows.append({"model": model, "variant": variant, "seed": "sd", "train_steps": steps,
                         **{k: float(np.std([v[k] for v in vals], ddof=1)) if len(vals) > 1 else np.nan
                            for k in METRICS}})

    for algo, spec in ALGOS.items():
        per_seed, recs = score_setup(algo, seeds, ds, setup, check)
        add(spec["label"], s["label"], per_seed, spec["steps"])
        if recs:
            curves[spec["label"]] = recs

    env = CustomPortfolioEnv(block="ppo_base", split="val", dataset=ds, execution=FROZEN["execution"],
                             fee=FROZEN["fee"], turnover_penalty=TURNOVER_PENALTY,
                             max_stock_weight=FROZEN["max_stock_weight"])

    def bh(obs, e):
        w = e.unwrapped.w_drifted
        return EQUAL if w[0] >= 1.0 else w
    for name, policy in ((f"Equal weight (1/{N_STOCKS}, daily)", lambda obs, e: EQUAL), (f"Buy and hold (1/{N_STOCKS})", bh)):
        rec = run_policy(env, policy)
        rows.append({"model": name, "variant": "reference", "seed": "-", "train_steps": 0, **full_metrics(rec)})
        curves[name] = [rec]

    table = pd.DataFrame(rows)
    os.makedirs(s["out"], exist_ok=True)
    out_csv = os.path.join(s["out"], s["summary"])
    table.to_csv(out_csv, index=False, float_format="%.6f")

    a, b = ds["split_index"][("ppo_base", "val")]
    print(f"\n{s['title']}. Scored period {ds['dates'][a]} to {ds['dates'][b]} ({b - a + 1} days). "
          f"Score of a seed: mean of the checkpoints at 90%, 95% and 100% of training; mean (SD) over seeds.")
    if check:
        print(f"check: checkpoints re-evaluated vs val_log.csv, max |Sharpe difference| {max(check):.1e}")
    mean = table[table.seed.str.startswith("mean") | (table.seed == "-")].set_index(["model", "variant"])
    sd = table[table.seed == "sd"].set_index(["model", "variant"])
    lines = []
    for key, r in mean.iterrows():
        e = sd.loc[key] if key in sd.index else None
        pm = lambda k, f: f.format(r[k]) + (f" ({f.format(e[k]).strip('+')})" if e is not None and
                                            np.isfinite(e[k]) else "")
        lines.append({"model": key[0], "variant": key[1].split(":")[0],
                      "return before fees": f"{r['annualized_return_before_fees']:+.1%}",
                      "return after fees": pm("annualized_return", "{:+.1%}"),
                      "volatility": f"{r['annualized_volatility']:.1%}",
                      "Sharpe rf0": pm("sharpe_rf0", "{:+.2f}"), "Sharpe rf2%": f"{r['sharpe_rf2pct']:+.2f}",
                      "MDD": f"{r['max_drawdown']:.1%}", "Calmar": f"{r['calmar']:+.2f}",
                      "turnover": pm("avg_daily_turnover", "{:.3f}"), "cash": f"{r['avg_cash_weight']:.3f}"})
    print(pd.DataFrame(lines).to_string(index=False))
    print(f"-> {out_csv}")
    plot(curves, os.path.join(s["out"], s["curves"]), s)


def plot(curves, path, s):
    """Portfolio value (mean over seeds and the three last checkpoints) with the references, and the cash weight
    (20-day mean)."""
    first = next(iter(curves.values()))[0]
    x = pd.to_datetime(np.array([first["dates"][0]] + first["dates"]).astype(str), format="%Y%m%d")
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(11, 7.2), sharex=True, gridspec_kw=dict(height_ratios=[3, 2]))
    for label, recs in curves.items():
        ref = label.startswith(("Equal", "Buy"))
        name = label if ref else f"{label} (mean of {len(recs) // 3} seeds x 3 last checkpoints)"
        ls = {f"Equal weight (1/{N_STOCKS}, daily)": "--", f"Buy and hold (1/{N_STOCKS})": ":"}.get(label, "-")
        ax.plot(x, np.mean([r["values"] for r in recs], 0), color=COLORS[label], lw=1.4 if ref else 1.9, ls=ls,
                label=name)
    ax.axhline(1.0, color="#999999", lw=0.8)
    ax.set_ylabel("Portfolio value (start = 1),\nnet of 5 bp trf fees")
    ax.set_title(f"{s['title']}: {x[0]:%Y-%m-%d} to {x[-1]:%Y-%m-%d}", fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.grid(axis="y", color="#e6e6e6")
    for label, recs in curves.items():
        if label.startswith(("Equal", "Buy")):
            continue
        cash = pd.Series(np.mean([r["cash"] for r in recs], 0)).rolling(20, min_periods=1).mean()
        bx.plot(x[1:], cash, color=COLORS[label], lw=1.6, label=label)
    bx.set_ylim(0, 1)
    bx.set_ylabel("Cash weight")
    bx.set_title("Cash weight (20-day mean; every account starts in cash)", fontsize=10, loc="left")
    bx.legend(fontsize=8, frameon=False, ncol=5, loc="upper right")
    bx.grid(axis="y", color="#e6e6e6")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"-> {path}")


# ---------------------------------------------------------------------------------------------- main
def main(setup="static"):
    ap = argparse.ArgumentParser(description=f"setup: {setup}")
    ap.add_argument("--algos", nargs="+", default=list(ALGOS), choices=list(ALGOS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2024])
    ap.add_argument("--eval-freq", type=int, default=EVAL_FREQ)
    ap.add_argument("--workers", type=int, default=10, help="training runs in parallel")
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    if not args.summary_only:
        ds, _ = time_split_dataset()
        jobs = [(a, sd_) for a in args.algos for sd_ in args.seeds]
        todo = [(a, sd_) for a, sd_ in jobs if args.retrain or not is_done(a, sd_, ds, args.eval_freq, setup)]
        for a, sd_ in jobs:
            print(f"{a} seed {sd_}: {'train' if (a, sd_) in todo else 'reuse (same settings)'}", flush=True)
        if todo:
            with ProcessPoolExecutor(max_workers=min(args.workers, len(todo)),
                                     mp_context=mp.get_context("spawn")) as pool:
                futures = {pool.submit(train_one, a, sd_, args.eval_freq, setup): (a, sd_) for a, sd_ in todo}
                for fut in as_completed(futures):
                    a, sd_ = futures[fut]
                    try:
                        _, _, last3, minutes = fut.result()
                        print(f"{a} seed {sd_}: mean val Sharpe of the last 3 checkpoints {last3:+.2f} "
                              f"({minutes:.1f} min)", flush=True)
                    except Exception as e:  # keep the other runs going
                        print(f"{a} seed {sd_}: ERROR {e!r}", flush=True)
    summarise(args.seeds, setup)


if __name__ == "__main__":
    main("static")
