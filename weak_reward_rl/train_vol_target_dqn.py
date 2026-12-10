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
import torch
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from base_common import (EVAL_FREQ, FRACTIONS, FROZEN, NORM_KWARGS, RESULTS, TRAIN_EPISODE_DAYS, TURNOVER_PENALTY,
                         env_config, full_metrics, run_episode, run_policy, split_dates, time_split_dataset)
from custom_portfolio_env import ENV_VERSION, MAX_STOCK_WEIGHT, N_STOCKS, CustomPortfolioEnv
from multihead_dqn import MultiHeadDQN
from orthogonal_macro import market_features
from data_features import load_price_frame, wide
from train_baselines import ALGOS, COLORS, EQUAL, METRICS, SETUPS, TAGS, CheckpointValidator, jsonable, score_setup
from vol_target import ALPHA_MIN, INCREMENT, TARGET_VOL, VolTargetDiscreteWrapper, alpha_series

OUT = os.path.join(RESULTS, "vol_target_dqn")
from custom_portfolio_env import N_ASSETS as _NA, N_FEATURES as _NF, N_STOCKS as _NS
BASE_N = _NS * _NF + _NA                  # the environment's observation: N x 9 + N + 1 = 2,001
EW_LABEL, BH_LABEL = f"Equal weight (1/{_NS}, daily)", f"Buy and hold (1/{_NS})"
STEPS = ALGOS["mhdqn"]["steps"]                                   # 150,000
DQN_KWARGS = ALGOS["mhdqn"]["kwargs"]                             # the static Multi-Head DQN, 3 increments
EXTRA_TURNOVER_PENALTY = SETUPS["static"]["extra_static"]         # 0.0025
LABEL = "VolTarget-MultiHeadDQN"
VT_EW, VT_EW_STEP = "VolTarget-EqualWeight (daily)", "VolTarget-EqualWeight, stepwise from cash"
COLORS = dict(COLORS, **{LABEL: "#8b0000", VT_EW: "#2e8b57", VT_EW_STEP: "#7fbf7f"})
PERIODS = (("2021 (start)", 20210101, 20211231), ("2022 (bear)", 20220101, 20221231), ("2023", 20230101, 20231231),
           ("2024", 20240101, 20241231))


# ---------------------------------------------------------------------------------------------- environments
def make_env(split, ds, alpha, train=False):
    env = CustomPortfolioEnv(block="ppo_base", split=split, dataset=ds, execution=FROZEN["execution"],
                             fee=FROZEN["fee"], turnover_penalty=TURNOVER_PENALTY,
                             max_stock_weight=FROZEN["max_stock_weight"],
                             episode_length=TRAIN_EPISODE_DAYS if train else None, random_start=train)
    return VolTargetDiscreteWrapper(env, alpha, ds["split_index"][("ppo_base", split)][0],
                                    INCREMENT, EXTRA_TURNOVER_PENALTY if train else 0.0)


def make_venvs(ds, alpha):
    train_venv = VecNormalize(DummyVecEnv([lambda: Monitor(make_env("train", ds, alpha, train=True))]),
                              gamma=DQN_KWARGS["gamma"], **NORM_KWARGS)
    val_venv = VecNormalize(DummyVecEnv([lambda: make_env("val", ds, alpha)]), training=False, **NORM_KWARGS)
    return train_venv, val_venv


def stepwise_rule(obs, env):
    """Move each stock by the increment that brings it closest to alpha_t / N."""
    held = env.unwrapped.w_held[1:]
    target = env.current_alpha() / N_STOCKS
    return np.argmin(np.abs(held[:, None] + env.increments[None, :] - target), 1)


def checks():
    """1. alpha_t uses no later price. 2. The observation is the environment's N x 9 + N + 1 numbers plus alpha_t. 3. Under
    random actions the stock share never exceeds alpha_t and no stock exceeds 3/N."""
    C = wide(load_price_frame(), "close").to_numpy()
    full = market_features(C)[:, 2]
    causal = all(np.allclose(market_features(C[:c + 1])[:, 2], full[:c + 1], rtol=0, atol=1e-12, equal_nan=True)
                 for c in (200, 1500, 3000, 4500))
    ds, _ = time_split_dataset()
    alpha, _ = alpha_series(ds)
    env = make_env("val", ds, alpha)
    obs, _ = env.reset()
    ok = obs.shape == (BASE_N + 1,) and np.array_equal(obs[:BASE_N], env.unwrapped._obs()) and obs[BASE_N] == np.float32(env.current_alpha())
    rng, excess, cap = np.random.default_rng(0), 0.0, 0.0
    done = False
    while not done:
        a = env.current_alpha()
        obs, _, t, tr, info = env.step(rng.integers(0, 3, N_STOCKS))
        excess = max(excess, info["weights"][1:].sum() - a)
        cap = max(cap, info["weights"][1:].max() - MAX_STOCK_WEIGHT)
        ok &= bool(np.array_equal(obs[:BASE_N], env.unwrapped._obs()))
        done = t or tr
    return causal, ok, excess, cap


# ---------------------------------------------------------------------------------------------- training
def run_settings(ds, eval_freq):
    return jsonable(dict(algorithm="vol_target_multihead_dqn", total_timesteps=STEPS, eval_freq=eval_freq,
                         hyperparameters=DQN_KWARGS, target_vol=TARGET_VOL, alpha_min=ALPHA_MIN, increment=INCREMENT,
                         extra_turnover_penalty_training=EXTRA_TURNOVER_PENALTY, checkpoints=list(TAGS),
                         vec_normalize=NORM_KWARGS, env=dict(env_config(ds), env_version=ENV_VERSION),
                         split=dict(fractions=list(FRACTIONS), **split_dates(ds))))


def is_done(seed, ds, eval_freq):
    d = os.path.join(OUT, f"seed{seed}")
    files = ["val_log.csv", "config.json"] + [f"ckpt_{t}.pt" for t in TAGS] + [f"vec_normalize_{t}.pkl" for t in TAGS]
    if not all(os.path.exists(os.path.join(d, f)) for f in files):
        return False
    old = json.load(open(os.path.join(d, "config.json")))
    return all(old.get(k) == v for k, v in run_settings(ds, eval_freq).items())


def train_one(seed, eval_freq):
    torch.set_num_threads(1)
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    with open(os.path.join(OUT, "logs", f"seed{seed}.log"), "w") as f, contextlib.redirect_stdout(f):
        out_dir = os.path.join(OUT, f"seed{seed}")
        os.makedirs(out_dir, exist_ok=True)
        ds, cuts = time_split_dataset()
        alpha, _ = alpha_series(ds)
        train_venv, val_venv = make_venvs(ds, alpha)
        with open(os.path.join(out_dir, "config.json"), "w") as g:
            json.dump(dict(run_settings(ds, eval_freq), seed=seed, cut_dates=cuts, torch=torch.__version__), g, indent=1)
        print(f"{LABEL} seed {seed}: {STEPS:,} steps", flush=True)
        t0 = time.time()
        v = CheckpointValidator(train_venv, val_venv, out_dir, STEPS, ext=".pt")
        MultiHeadDQN(train_venv, seed=seed, obs_dim=BASE_N + 1, **DQN_KWARGS).learn(STEPS, v, eval_freq)
        minutes = (time.time() - t0) / 60
        print(f"{LABEL} seed {seed}: done in {minutes:.1f} min", flush=True)
    last3 = [r["sharpe_rf0"] for r in v.rows if r["checkpoint"]]
    return seed, float(np.mean(last3)), minutes


# ---------------------------------------------------------------------------------------------- evaluation
def score_stepA(seeds, ds, alpha, check):
    per_seed, recs = [], []
    for seed in seeds:
        d = os.path.join(OUT, f"seed{seed}")
        if not os.path.exists(os.path.join(d, "ckpt_100.pt")):
            continue
        log = pd.read_csv(os.path.join(d, "val_log.csv"), dtype={"checkpoint": str})
        ms = []
        for tag in TAGS:
            venv = VecNormalize.load(os.path.join(d, f"vec_normalize_{tag}.pkl"),
                                     DummyVecEnv([lambda: make_env("val", ds, alpha)]))
            venv.training, venv.norm_reward = False, False
            rec = run_episode(MultiHeadDQN.load(os.path.join(d, f"ckpt_{tag}.pt")), venv)
            m = full_metrics(rec)
            logged = log.loc[log.checkpoint.fillna("").str.zfill(3) == tag, "sharpe_rf0"]
            if len(logged):
                check.append(abs(m["sharpe_rf0"] - logged.iloc[-1]))
            ms.append(m)
            recs.append(rec)
        per_seed.append((seed, {k: float(np.mean([m[k] for m in ms])) for k in METRICS}))
    return per_seed, recs


def by_period(dates, values):
    dates = np.asarray(dates)
    return {name: float(np.mean(np.asarray(values)[(dates >= a) & (dates <= b)])) for name, a, b in PERIODS
            if ((dates >= a) & (dates <= b)).any()}


def summarise(seeds):
    ds, _ = time_split_dataset()
    alpha, sigma = alpha_series(ds)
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

    per_seed, recs = score_stepA(seeds, ds, alpha, check)
    add(LABEL, "step A, static rules", per_seed, STEPS)
    curves[LABEL] = recs
    for algo, ref_label, steps in (("mhdqn", "Multi-Head DQN", 150_000), ("ppo", "PPO", 500_000)):
        per_seed, recs = score_setup(algo, seeds, ds, "static", check)
        add(ref_label, "static round (official leaderboard)", per_seed, steps)
        curves[ref_label] = recs

    lo = ds["split_index"][("ppo_base", "val")][0]
    plain = CustomPortfolioEnv(block="ppo_base", split="val", dataset=ds, execution=FROZEN["execution"],
                               fee=FROZEN["fee"], turnover_penalty=TURNOVER_PENALTY,
                               max_stock_weight=FROZEN["max_stock_weight"])

    def vt_ew(obs, e):
        a = alpha[lo + min(e.unwrapped.step_idx, len(e.unwrapped.features) - 1)]
        return np.concatenate([[1.0 - a], np.full(N_STOCKS, a / N_STOCKS)])

    def bh(obs, e):
        w = e.unwrapped.w_drifted
        return EQUAL if w[0] >= 1.0 else w
    refs = [(VT_EW, plain, vt_ew), (VT_EW_STEP, make_env("val", ds, alpha), stepwise_rule),
            (EW_LABEL, plain, lambda obs, e: EQUAL), (BH_LABEL, plain, bh)]
    for name, env, policy in refs:
        rec = run_policy(env, policy)
        rows.append({"model": name, "variant": "rule / reference", "seed": "-", "train_steps": 0, **full_metrics(rec)})
        curves[name] = [rec]

    table = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    out_csv = os.path.join(OUT, "summary.csv")
    a, b = ds["split_index"][("ppo_base", "val")]
    dates = ds["dates"][a:b + 1]
    cash = {name: by_period(recs[0]["dates"], np.mean([r["cash"] for r in recs], 0)) for name, recs in curves.items()
            if recs}
    cash["alpha_t (cap)"] = by_period(dates, alpha[a:b + 1])
    cash["sigma_mkt (annualised)"] = by_period(dates, sigma[a:b + 1])
    cash_table = pd.DataFrame(cash).T
    for col in cash_table.columns:
        table[f"cash {col}"] = table.model.map(lambda m: cash_table.loc[m, col] if m in cash_table.index else np.nan)
    table.to_csv(out_csv, index=False, float_format="%.6f")
    cash_table.to_csv(os.path.join(OUT, "cash_by_period.csv"), float_format="%.4f")

    print(f"\nStep A vs the baselines. Scored period {ds['dates'][a]} to {ds['dates'][b]} ({b - a + 1} days). "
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
        lines.append({"model": m, "before fees": f"{r['annualized_return_before_fees']:+.1%}",
                      "after fees": pm("annualized_return", "{:+.1%}"), "vol": f"{r['annualized_volatility']:.1%}",
                      "Sharpe rf0": pm("sharpe_rf0", "{:+.2f}"), "Sharpe rf2%": f"{r['sharpe_rf2pct']:+.2f}",
                      "MDD": pm("max_drawdown", "{:.1%}"), "Calmar": f"{r['calmar']:+.2f}",
                      "turnover": f"{r['avg_daily_turnover']:.3f}", "cash": f"{r['avg_cash_weight']:.3f}"})
    print(pd.DataFrame(lines).to_string(index=False))
    print("\nMean cash weight by period (and the cap alpha_t, the index volatility):")
    print(cash_table.map(lambda x: f"{x:.2f}").to_string())
    print(f"-> {out_csv}")
    plot(curves, alpha[a:b + 1], os.path.join(OUT, "curves.png"))


def plot(curves, alpha, path):
    first = next(iter(curves.values()))[0]
    x = pd.to_datetime(np.array([first["dates"][0]] + first["dates"]).astype(str), format="%Y%m%d")
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(11, 8.5), sharex=True, gridspec_kw=dict(height_ratios=[3, 2]))
    for a in (ax, bx):
        a.axvspan(pd.Timestamp("2022-01-01"), pd.Timestamp("2022-10-12"), color="#f2f2f2", zorder=0)
    styles = {EW_LABEL: "--", BH_LABEL: ":", VT_EW: "-.", VT_EW_STEP: "-."}
    for label, recs in curves.items():
        if not recs:
            continue
        learned = label in (LABEL, "Multi-Head DQN", "PPO")
        name = (f"{label} (mean of {len(recs) // 3} seeds x 3 last checkpoints)" + ("" if label == LABEL else
                ", static round")) if learned else label
        ax.plot(x, np.mean([r["values"] for r in recs], 0), color=COLORS[label], lw=2.0 if learned else 1.4,
                ls=styles.get(label, "-"), label=name)
        if label not in (EW_LABEL, BH_LABEL):
            c = pd.Series(np.mean([r["cash"] for r in recs], 0)).rolling(20, min_periods=1).mean()
            bx.plot(x[1:], c, color=COLORS[label], lw=1.8 if learned else 1.2, ls=styles.get(label, "-"), label=label)
    bx.plot(x[1:], 1.0 - alpha, color="#999999", lw=1.0, ls=":", label="1 - alpha_t (minimum cash)")
    ax.axhline(1.0, color="#999999", lw=0.8)
    ax.set_ylabel("Portfolio value (start = 1),\nnet of 5 bp trf fees")
    ax.set_title(f"Step A {LABEL} vs the static round: validation period {x[0]:%Y-%m-%d} to {x[-1]:%Y-%m-%d} "
                 f"(shaded: 2022 bear market to the October low)", fontsize=10, loc="left")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    ax.grid(axis="y", color="#e6e6e6")
    bx.set_ylim(0, 1)
    bx.set_ylabel("Cash weight")
    bx.set_title("Cash weight (20-day mean; the learned accounts start in cash)", fontsize=10, loc="left")
    bx.legend(fontsize=7.5, frameon=False, ncol=3, loc="upper right")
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
    args = ap.parse_args()
    if not args.summary_only:
        causal, ok, excess, cap = checks()
        print(f"checks: alpha_t uses no later price: {causal}; observation = environment's + alpha_t: {ok}; "
              f"max (stock share - alpha_t) {excess:.1e}; max (stock weight - 3/N) {cap:.1e}", flush=True)
        assert causal and ok and excess <= 1e-12 and cap <= 1e-12
        ds, _ = time_split_dataset()
        todo = [s for s in args.seeds if args.retrain or not is_done(s, ds, args.eval_freq)]
        for s in args.seeds:
            print(f"{LABEL} seed {s}: {'train' if s in todo else 'reuse (same settings)'}", flush=True)
        if todo:
            with ProcessPoolExecutor(max_workers=min(args.workers, len(todo)),
                                     mp_context=mp.get_context("spawn")) as pool:
                futures = {pool.submit(train_one, s, args.eval_freq): s for s in todo}
                for fut in as_completed(futures):
                    s = futures[fut]
                    try:
                        _, last3, minutes = fut.result()
                        print(f"{LABEL} seed {s}: mean val Sharpe of the last 3 checkpoints {last3:+.2f} "
                              f"({minutes:.1f} min)", flush=True)
                    except Exception as e:  # keep the other runs going
                        print(f"{LABEL} seed {s}: ERROR {e!r}", flush=True)
    summarise(args.seeds)


if __name__ == "__main__":
    main()
