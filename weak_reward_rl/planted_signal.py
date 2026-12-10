import os
os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")

import argparse
import contextlib
import json
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from base_common import NORM_KWARGS, full_metrics, run_episode, run_policy, time_split_dataset
from train_baselines import METRICS, TAGS, CheckpointValidator, ValidationCallback
from universe import HERE, INNER, TEST
import train_noise_reduced_ppo as nr
from factored_ppo import FactoredPPO
import train_orthogonal_macro_ppo as step1

OUT = os.path.join(HERE, "results_sp200_planted")
LEVELS = (0.01, 0.02, 0.04, 0.08)
FEATURE = "logret_20"
SEEDS = (42, 100, 2024)
MODELS = {"nr": "NoiseReduced-PPO (1 + 2 + 3)", "nrh": "NoiseReduced-PPO + beta hedge (1 + 2 + 3 + 4)",
          "step1": "OrthogonalMacro-PPO, noise 0.14 (Step 1)"}
FOLDERS = {"nr": os.path.join("noise_reduced_ppo", "full"), "nrh": os.path.join("noise_reduced_ppo", "full_hedge"),
           "step1": os.path.join("orthogonal_macro_ppo", "log_std_-2")}
EVAL_FREQ = {"nr": 200_000, "nrh": 200_000, "step1": 50_000}        # only the 90 / 95 / 100% checkpoints are used
assert not (INNER or TEST), "the planted experiment uses the standard split (training and validation only)"


# ---------------------------------------------------------------------------------------------- data
def planted_signal(ds):
    """g (T, N): the planted feature, standardised across the stocks of each decision day."""
    k = list(ds["feature_names"]).index(FEATURE)
    return np.stack([nr.standardise(f)[:, k] for f in ds["features"]])


def planted(ic):
    """The dataset with the signal planted at strength ic, and the scale c."""
    ds, cuts = time_split_dataset()
    ds = dict(ds)
    g = planted_signal(ds)
    lo, hi = ds["split_index"][("ppo_base", "train")]
    s = float(np.median(np.log(ds["price_relatives"][lo:hi + 1, 1:]).std(1)))
    c = ic * s
    for key in ("price_relatives", "holding_relatives"):
        x = np.array(ds[key], np.float64, copy=True)
        x[:, 1:] *= np.exp(c * g)
        ds[key] = x
    return ds, cuts, c, s


def detection(ds, g, split="train"):
    """Fama-MacBeth: mean daily cross-sectional correlation of g with the log price relatives, and its t-statistic."""
    lo, hi = ds["split_index"][("ppo_base", split)]
    r = np.log(ds["price_relatives"][lo:hi + 1, 1:])
    x = g[lo:hi + 1]
    xc, rc = x - x.mean(1, keepdims=True), r - r.mean(1, keepdims=True)
    ic = (xc * rc).sum(1) / np.sqrt((xc ** 2).sum(1) * (rc ** 2).sum(1))
    return float(ic.mean()), float(ic.mean() / ic.std(ddof=1) * np.sqrt(len(ic)))


# ---------------------------------------------------------------------------------------------- training
def folder(model, ic, seed=None):
    d = os.path.join(OUT, FOLDERS[model], f"ic{ic:g}")
    return d if seed is None else os.path.join(d, f"seed{seed}")


def train_one(model, ic, seed):
    torch.set_num_threads(1)
    out_dir = folder(model, ic, seed)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "train.log"), "w") as f, contextlib.redirect_stdout(f):
        ds, cuts, c, s = planted(ic)
        market = step1.market_features_for(ds)
        if model in ("nr", "nrh"):
            variant = "full" if model == "nr" else "full_hedge"
            v, kw = nr.VARIANTS[variant], nr.ppo_kwargs(variant)
            hedge = nr.hedge_inputs(ds) if model == "nrh" else None
            train_venv = VecNormalize(DummyVecEnv([lambda: Monitor(nr.make_env("train", ds, market, True, True, hedge))]
                                                  * v["n_envs"]), gamma=kw["gamma"], **NORM_KWARGS)
            val_venv = VecNormalize(DummyVecEnv([lambda: nr.make_env("val", ds, market, False, True)]),
                                    training=False, **NORM_KWARGS)
            algo = FactoredPPO if model == "nrh" else PPO
            agent = algo(nr.FactorTiltPolicy, train_venv, seed=seed, device="cpu", verbose=0, **kw)
            steps = v["steps"]
        else:
            kw = step1.ppo_kwargs(-2.0)
            train_venv, val_venv = step1.make_venvs(ds, market)
            agent = PPO(step1.OrthogonalMacroPolicy, train_venv, seed=seed, device="cpu", verbose=0, **kw)
            steps = step1.STEPS
        json.dump(dict(model=MODELS[model], ic=ic, c=c, s=s, feature=FEATURE, seed=seed, steps=steps, cut_dates=cuts,
                       ppo={k: str(x) for k, x in kw.items()}), open(os.path.join(out_dir, "config.json"), "w"),
                  indent=1)
        t0 = time.time()
        val = CheckpointValidator(train_venv, val_venv, out_dir, steps)
        agent.learn(total_timesteps=steps, callback=ValidationCallback(val, EVAL_FREQ[model]))
        print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return model, ic, seed


# ---------------------------------------------------------------------------------------------- scoring
def exposure(rec, g, row0):
    """Mean over days of the stock sleeve's exposure to g: sum_i (w_i / stock share) g_i, in standard deviations."""
    W = np.stack(rec["weights"])
    p = W[:, 1:] / np.maximum(W[:, 1:].sum(1, keepdims=True), 1e-12)
    return float(np.mean((p * g[row0:row0 + len(W)]).sum(1)))


def score(model, ic, ds, market, g):
    row0 = ds["split_index"][("ppo_base", "val")][0]
    factor = model in ("nr", "nrh")
    custom = {"policy_class": nr.FactorTiltPolicy if factor else step1.OrthogonalMacroPolicy}
    rows = []
    for seed in SEEDS:
        d = folder(model, ic, seed)
        if not os.path.exists(os.path.join(d, "ckpt_100.zip")):
            continue
        ms = []
        for tag in TAGS:
            venv = VecNormalize.load(os.path.join(d, f"vec_normalize_{tag}.pkl"),
                                     DummyVecEnv([lambda: nr.make_env("val", ds, market, False, factor)]))
            venv.training, venv.norm_reward = False, False
            rec = run_episode(PPO.load(os.path.join(d, f"ckpt_{tag}.zip"), device="cpu", custom_objects=custom), venv)
            ms.append(dict(full_metrics(rec), exposure=exposure(rec, g, row0)))
        rows.append(dict(model=MODELS[model], ic=ic, seed=seed, **{k: float(np.mean([m[k] for m in ms]))
                                                                   for k in list(METRICS) + ["exposure"]}))
    return rows


def references(ic, ds, market, g):
    row0 = ds["split_index"][("ppo_base", "val")][0]
    out = []
    for name, action in (("Equal weight (stepwise, share 0.98)", np.r_[1.0, np.zeros(nr.K)]),
                         ("Oracle tilt toward g (z = e_g, share 0.98)",
                          np.r_[1.0, np.eye(nr.K)[list(ds["feature_names"]).index(FEATURE)]])):
        env = nr.make_env("val", ds, market, False, True)
        rec = run_policy(env, lambda obs, e, a=action: a)
        out.append(dict(model=name, ic=ic, seed="-", **full_metrics(rec), exposure=exposure(rec, g, row0)))
    return out


def summary():
    rows, det = [], []
    for ic in (0.0,) + LEVELS:
        ds, _, c, s = planted(ic)
        market = step1.market_features_for(ds)
        g = planted_signal(ds)
        m_tr, t_tr = detection(ds, g, "train")
        m_va, t_va = detection(ds, g, "val")
        det.append(dict(ic=ic, c=c, ic_train=m_tr, t_train=t_tr, ic_val=m_va, t_val=t_va))
        rows += references(ic, ds, market, g)
        for model in MODELS:
            rows += score(model, ic, ds, market, g) if ic > 0 else []
    t = pd.DataFrame(rows)
    d = pd.DataFrame(det)
    os.makedirs(OUT, exist_ok=True)
    t.to_csv(os.path.join(OUT, "planted_summary.csv"), index=False, float_format="%.6f")
    d.to_csv(os.path.join(OUT, "planted_detection.csv"), index=False, float_format="%.6f")
    pd.set_option("display.width", 220)
    print(d.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    cols = ["annualized_return", "annualized_volatility", "sharpe_rf0", "avg_cash_weight", "avg_daily_turnover", "exposure"]
    print(t.groupby(["ic", "model"])[cols].agg(["mean", "std"]).round(4).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--ic", type=float)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    if not args.summary_only:
        print(train_one(args.model, args.ic, args.seed), flush=True)
    else:
        summary()


if __name__ == "__main__":
    main()
