import os
os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")

import argparse
import contextlib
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
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from base_common import (EVAL_FREQ, FRACTIONS, FROZEN, NORM_KWARGS, RESULTS, TRAIN_EPISODE_DAYS, TURNOVER_PENALTY,
                         env_config, full_metrics, run_episode, run_policy, split_dates, time_split_dataset)
from custom_portfolio_env import ENV_VERSION, CustomPortfolioEnv
from orthogonal_macro import (ALPHA_SCALE, MACRO, OBS_DIM, TARGET_STEP, HierarchicalTargetWrapper,
                              MacroRegimeObsWrapper, OrthogonalMacroPolicy, actor_parameters, market_features,
                              market_features_for)
from data_features import load_price_frame, wide
from train_baselines import (COLORS, EQUAL, METRICS, SETUPS, TAGS, CheckpointValidator, ValidationCallback, jsonable,
                              score_setup)

OUT = os.path.join(RESULTS, "orthogonal_macro_ppo")


def folder(log_std_init=None):
    """Results folder of a noise setting; None is Stable-Baselines3's default, log std 0."""
    return os.path.join(OUT, f"log_std_{0.0 if log_std_init is None else log_std_init:g}")


from custom_portfolio_env import N_ASSETS as _NA, N_FEATURES as _NF, N_STOCKS as _NS
BASE_N = _NS * _NF + _NA                  # the environment's observation: N x 9 + N + 1 = 2,001
EW_LABEL, BH_LABEL = f"Equal weight (1/{_NS}, daily)", f"Buy and hold (1/{_NS})"
STEPS = 500_000
EXTRA_TURNOVER_PENALTY = SETUPS["static"]["extra_static"]          # 0.0025
PPO_KWARGS = dict(learning_rate=1e-4, n_steps=252, batch_size=64, n_epochs=8, gamma=0.99, gae_lambda=0.95,
                  clip_range=0.1, ent_coef=0.01, max_grad_norm=0.5)
LABEL = "OrthogonalMacro-PPO"
COLORS = dict(COLORS, **{LABEL: "#0b3d91"})
PERIODS = (("2021 (start)", 20210101, 20211231), ("2022 (bear)", 20220101, 20221231), ("2023", 20230101, 20231231),
           ("2024", 20240101, 20241231))


# ---------------------------------------------------------------------------------------------- environments
def make_env(split, ds, market, train=False):
    env = CustomPortfolioEnv(block="ppo_base", split=split, dataset=ds, execution=FROZEN["execution"],
                             fee=FROZEN["fee"], turnover_penalty=TURNOVER_PENALTY,
                             max_stock_weight=FROZEN["max_stock_weight"],
                             episode_length=TRAIN_EPISODE_DAYS if train else None, random_start=train)
    env = HierarchicalTargetWrapper(env, TARGET_STEP, EXTRA_TURNOVER_PENALTY if train else 0.0)
    return MacroRegimeObsWrapper(env, market, ds["split_index"][("ppo_base", split)][0])


def make_venvs(ds, market):
    train_venv = VecNormalize(DummyVecEnv([lambda: Monitor(make_env("train", ds, market, train=True))]),
                              gamma=PPO_KWARGS["gamma"], **NORM_KWARGS)
    val_venv = VecNormalize(DummyVecEnv([lambda: make_env("val", ds, market)]), training=False, **NORM_KWARGS)
    return train_venv, val_venv


def checks():
    """1. The market features of day t do not change when later prices are dropped. 2. The observation has the
    environment's numbers first, then the 6 macro inputs. 3. Size of the actor."""
    C = wide(load_price_frame(), "close").to_numpy()
    full = market_features(C)
    ok = all(np.allclose(market_features(C[:c + 1]), full[:c + 1], rtol=0, atol=1e-12, equal_nan=True)
             for c in (200, 1500, 3000, 4500))
    ds, _ = time_split_dataset()
    market = market_features_for(ds)
    env = make_env("val", ds, market)
    obs, _ = env.reset()
    same = np.array_equal(obs[:BASE_N], env.unwrapped._obs()[:BASE_N]) and obs.shape == (OBS_DIM,)
    for _ in range(30):
        obs, *_ = env.step(np.random.uniform(-1, 1, _NA))
    same &= bool(np.array_equal(obs[:BASE_N], env.unwrapped._obs()))
    venv, _ = make_venvs(ds, market)
    model = PPO(OrthogonalMacroPolicy, venv, device="cpu", **PPO_KWARGS)
    return ok, same, actor_parameters(model.policy)


# ---------------------------------------------------------------------------------------------- training
def ppo_kwargs(log_std_init=None):
    return dict(PPO_KWARGS, policy_kwargs=dict(log_std_init=log_std_init)) if log_std_init is not None else PPO_KWARGS


def run_settings(ds, eval_freq, log_std_init=None):
    return jsonable(dict(algorithm="orthogonal_macro_ppo", total_timesteps=STEPS, eval_freq=eval_freq,
                         ppo=ppo_kwargs(log_std_init),
                         macro_features=list(MACRO), alpha_scale=ALPHA_SCALE, target_step=TARGET_STEP,
                         extra_turnover_penalty_training=EXTRA_TURNOVER_PENALTY, checkpoints=list(TAGS),
                         vec_normalize=NORM_KWARGS, env=dict(env_config(ds), env_version=ENV_VERSION),
                         split=dict(fractions=list(FRACTIONS), **split_dates(ds))))


def is_done(seed, ds, eval_freq, log_std_init=None):
    d = os.path.join(folder(log_std_init), f"seed{seed}")
    files = ["val_log.csv", "config.json"] + [f"ckpt_{t}.zip" for t in TAGS] + [f"vec_normalize_{t}.pkl" for t in TAGS]
    if not all(os.path.exists(os.path.join(d, f)) for f in files):
        return False
    old = json.load(open(os.path.join(d, "config.json")))
    return all(old.get(k) == v for k, v in run_settings(ds, eval_freq, log_std_init).items())


def train_one(seed, eval_freq, log_std_init=None):
    torch.set_num_threads(1)
    out = folder(log_std_init)
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    with open(os.path.join(out, "logs", f"seed{seed}.log"), "w") as f, contextlib.redirect_stdout(f):
        out_dir = os.path.join(out, f"seed{seed}")
        os.makedirs(out_dir, exist_ok=True)
        ds, cuts = time_split_dataset()
        market = market_features_for(ds)
        train_venv, val_venv = make_venvs(ds, market)
        model = PPO(OrthogonalMacroPolicy, train_venv, seed=seed, device="cpu", verbose=0, **ppo_kwargs(log_std_init))
        config = dict(run_settings(ds, eval_freq, log_std_init), seed=seed, cut_dates=cuts,
                      actor_parameters=actor_parameters(model.policy),
                      stable_baselines3=stable_baselines3.__version__, torch=torch.__version__)
        with open(os.path.join(out_dir, "config.json"), "w") as g:
            json.dump(config, g, indent=1)
        print(f"{LABEL} seed {seed}: {STEPS:,} steps", flush=True)
        t0 = time.time()
        v = CheckpointValidator(train_venv, val_venv, out_dir, STEPS)
        model.learn(total_timesteps=STEPS, callback=ValidationCallback(v, eval_freq))
        minutes = (time.time() - t0) / 60
        print(f"{LABEL} seed {seed}: done in {minutes:.1f} min", flush=True)
    last3 = [r["sharpe_rf0"] for r in v.rows if r["checkpoint"]]
    return seed, float(np.mean(last3)), minutes


# ---------------------------------------------------------------------------------------------- evaluation
def score_step1(seeds, ds, market, check, log_std_init=None):
    per_seed, recs = [], []
    for seed in seeds:
        d = os.path.join(folder(log_std_init), f"seed{seed}")
        if not os.path.exists(os.path.join(d, "ckpt_100.zip")):
            continue
        log = pd.read_csv(os.path.join(d, "val_log.csv"), dtype={"checkpoint": str})
        ms = []
        for tag in TAGS:
            venv = VecNormalize.load(os.path.join(d, f"vec_normalize_{tag}.pkl"),
                                     DummyVecEnv([lambda: make_env("val", ds, market)]))
            venv.training, venv.norm_reward = False, False
            rec = run_episode(PPO.load(os.path.join(d, f"ckpt_{tag}.zip"), device="cpu"), venv)
            m = full_metrics(rec)
            logged = log.loc[log.checkpoint.fillna("").str.zfill(3) == tag, "sharpe_rf0"]
            if len(logged):
                check.append(abs(m["sharpe_rf0"] - logged.iloc[-1]))
            ms.append(m)
            recs.append(rec)
        per_seed.append((seed, {k: float(np.mean([m[k] for m in ms])) for k in METRICS}))
    return per_seed, recs


def cash_by_period(recs):
    dates = np.array(recs[0]["dates"])
    cash = np.mean([r["cash"] for r in recs], 0)
    return {name: float(cash[(dates >= a) & (dates <= b)].mean()) for name, a, b in PERIODS
            if ((dates >= a) & (dates <= b)).any()}


def summarise(seeds, log_std_init=None, label=LABEL):
    out = folder(log_std_init)
    ds, _ = time_split_dataset()
    market = market_features_for(ds)
    rows, curves, check = [], {}, []

    def add(model, variant, per_seed, steps):
        for s, m in per_seed:
            rows.append({"model": model, "variant": variant, "seed": str(s), "train_steps": steps, **m})
        if per_seed:
            vals = [m for _, m in per_seed]
            rows.append({"model": model, "variant": variant, "seed": f"mean of {len(vals)}", "train_steps": steps,
                         **{k: float(np.mean([v[k] for v in vals])) for k in METRICS}})
            rows.append({"model": model, "variant": variant, "seed": "sd", "train_steps": steps,
                         **{k: float(np.std([v[k] for v in vals], ddof=1)) if len(vals) > 1 else np.nan
                            for k in METRICS}})

    per_seed, recs = score_step1(seeds, ds, market, check, log_std_init)
    add(label, "step 1", per_seed, STEPS)
    curves[label] = recs
    for algo, ref_label, steps in (("ppo", "PPO", 500_000), ("mhdqn", "Multi-Head DQN", 150_000)):
        per_seed, recs = score_setup(algo, seeds, ds, "static", check)
        add(ref_label, "baseline, part (2)", per_seed, steps)
        curves[ref_label] = recs
    env = CustomPortfolioEnv(block="ppo_base", split="val", dataset=ds, execution=FROZEN["execution"],
                             fee=FROZEN["fee"], turnover_penalty=TURNOVER_PENALTY,
                             max_stock_weight=FROZEN["max_stock_weight"])

    def bh(obs, e):
        w = e.unwrapped.w_drifted
        return EQUAL if w[0] >= 1.0 else w
    for name, policy in ((EW_LABEL, lambda obs, e: EQUAL), (BH_LABEL, bh)):
        rec = run_policy(env, policy)
        rows.append({"model": name, "variant": "reference", "seed": "-", "train_steps": 0, **full_metrics(rec)})
        curves[name] = [rec]

    table = pd.DataFrame(rows)
    os.makedirs(out, exist_ok=True)
    out_csv = os.path.join(out, "summary.csv")
    table.to_csv(out_csv, index=False, float_format="%.6f")
    a, b = ds["split_index"][("ppo_base", "val")]
    print(f"\nStep 1 vs the baselines. Scored period {ds['dates'][a]} to {ds['dates'][b]} ({b - a + 1} days). "
          f"Score of a seed: mean of the checkpoints at 90%, 95% and 100% of training; "
          f"mean (SD) over seeds.")
    if check:
        print(f"check: checkpoints re-evaluated vs val_log.csv, max |Sharpe difference| {max(check):.1e}")
    mean = table[table.seed.str.startswith("mean") | (table.seed == "-")].set_index("model")
    sd = table[table.seed == "sd"].set_index("model")
    lines = []
    for m, r in mean.iterrows():
        e = sd.loc[m] if m in sd.index else None
        pm = lambda k, f: f.format(r[k]) + (f" ({f.format(e[k]).strip('+')})" if e is not None and
                                            np.isfinite(e[k]) else "")
        lines.append({"model": m, "return before fees": f"{r['annualized_return_before_fees']:+.1%}",
                      "return after fees": pm("annualized_return", "{:+.1%}"),
                      "volatility": f"{r['annualized_volatility']:.1%}",
                      "Sharpe rf0": pm("sharpe_rf0", "{:+.2f}"), "Sharpe rf2%": f"{r['sharpe_rf2pct']:+.2f}",
                      "MDD": f"{r['max_drawdown']:.1%}", "Calmar": f"{r['calmar']:+.2f}",
                      "turnover": pm("avg_daily_turnover", "{:.3f}"), "cash": pm("avg_cash_weight", "{:.3f}")})
    print(pd.DataFrame(lines).to_string(index=False))
    timing = {name: cash_by_period(recs) for name, recs in curves.items() if recs and not name.startswith(("Equal", "Buy"))}
    print("\nMean cash weight by period (timing diagnostic):")
    print(pd.DataFrame(timing).T.map(lambda x: f"{x:.2f}").to_string())
    pd.DataFrame(timing).T.to_csv(os.path.join(out, "cash_by_period.csv"), float_format="%.4f")
    print(f"-> {out_csv}")
    plot(curves, os.path.join(out, "curves.png"), label)


def plot(curves, path, label_main=LABEL):
    first = next(iter(curves.values()))[0]
    x = pd.to_datetime(np.array([first["dates"][0]] + first["dates"]).astype(str), format="%Y%m%d")
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(11, 8), sharex=True, gridspec_kw=dict(height_ratios=[3, 2]))
    for a in (ax, bx):
        a.axvspan(pd.Timestamp("2022-01-01"), pd.Timestamp("2022-10-12"), color="#f2f2f2", zorder=0)
    for label, recs in curves.items():
        if not recs:
            continue
        ref = label.startswith(("Equal", "Buy"))
        name = label if ref else (f"{label} (mean of {len(recs) // 3} seeds x 3 last checkpoints)"
                                  + ("" if label == label_main else ", part (2)"))
        ls = {EW_LABEL: "--", BH_LABEL: ":"}.get(label, "-")
        ax.plot(x, np.mean([r["values"] for r in recs], 0), color=COLORS.get(label, COLORS[LABEL]),
                lw=1.4 if ref else 2.0, ls=ls,
                label=name)
        if not ref:
            cash = pd.Series(np.mean([r["cash"] for r in recs], 0)).rolling(20, min_periods=1).mean()
            bx.plot(x[1:], cash, color=COLORS.get(label, COLORS[LABEL]), lw=1.8, label=label)
    ax.axhline(1.0, color="#999999", lw=0.8)
    ax.set_ylabel("Portfolio value (start = 1),\nnet of 5 bp trf fees")
    ax.set_title(f"Step 1 {label_main} vs the baselines: {x[0]:%Y-%m-%d} to {x[-1]:%Y-%m-%d} "
                 f"(shaded: 2022 bear market to the October low)", fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.grid(axis="y", color="#e6e6e6")
    bx.set_ylim(0, 1)
    bx.set_ylabel("Cash weight")
    bx.set_title("Cash weight (20-day mean; every account starts in cash)", fontsize=10, loc="left")
    bx.legend(fontsize=8, frameon=False, ncol=3, loc="upper right")
    bx.grid(axis="y", color="#e6e6e6")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"-> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2024])
    ap.add_argument("--eval-freq", type=int, default=EVAL_FREQ)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--log-std-init", type=float, default=None, help="variant: initial log std of the policy")
    args = ap.parse_args()
    label = LABEL if args.log_std_init is None else f"{LABEL} (log_std_init {args.log_std_init:g})"
    if not args.summary_only:
        no_lookahead, obs_ok, n_actor = checks()
        print(f"checks: market features use no later prices: {no_lookahead}; environment observations unchanged, "
              f"plus 6 macro inputs: {obs_ok}; actor parameters: {n_actor}", flush=True)
        assert no_lookahead and obs_ok
        ds, _ = time_split_dataset()
        todo = [s for s in args.seeds if args.retrain or not is_done(s, ds, args.eval_freq, args.log_std_init)]
        for s in args.seeds:
            print(f"{LABEL} seed {s}: {'train' if s in todo else 'reuse (same settings)'}", flush=True)
        if todo:
            with ProcessPoolExecutor(max_workers=min(args.workers, len(todo)),
                                     mp_context=mp.get_context("spawn")) as pool:
                futures = {pool.submit(train_one, s, args.eval_freq, args.log_std_init): s for s in todo}
                for fut in as_completed(futures):
                    s = futures[fut]
                    try:
                        _, last3, minutes = fut.result()
                        print(f"{LABEL} seed {s}: mean val Sharpe of the last 3 checkpoints {last3:+.2f} "
                              f"({minutes:.1f} min)", flush=True)
                    except Exception as e:  # keep the other runs going
                        print(f"{LABEL} seed {s}: ERROR {e!r}", flush=True)
    summarise(args.seeds, args.log_std_init, label)


if __name__ == "__main__":
    main()
