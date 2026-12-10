import argparse
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from base_common import FROZEN, TURNOVER_PENALTY, run_policy, time_split_dataset
from custom_portfolio_env import CustomPortfolioEnv
from train_baselines import EQUAL, score_setup
from universe import RESULTS_ROOT
import train_orthogonal_macro_ppo as step1
import train_noise_reduced_ppo as nr

OUT = os.path.join(RESULTS_ROOT, "bootstrap")
B, SEED, BLOCKS = 10_000, 0, (10, 21, 63)


def daily(rec):
    v = np.asarray(rec["values"], np.float64)
    return v[1:] / v[:-1] - 1.0


def collect(noise_reduced=()):
    ds, _ = time_split_dataset()
    market = step1.market_features_for(ds)
    out, check = {}, []
    _, recs = step1.score_step1([42, 100, 2024], ds, market, check, -2.0)
    out["OrthogonalMacro-PPO (noise 0.14)"] = recs
    _, recs = score_setup("mhdqn", [42, 100, 2024], ds, "static", check)
    out["Multi-Head DQN"] = recs
    for v in noise_reduced:
        per_seed, recs = nr.score(v, ds=ds, market=market)
        assert len(per_seed) == 3, v
        out[nr.LABELS[v]] = recs
    env = CustomPortfolioEnv(block="ppo_base", split="val", dataset=ds, execution=FROZEN["execution"],
                             fee=FROZEN["fee"], turnover_penalty=TURNOVER_PENALTY,
                             max_stock_weight=FROZEN["max_stock_weight"])
    out["Equal weight"] = [run_policy(env, lambda obs, e: EQUAL)]
    dates = out["Equal weight"][0]["dates"]
    assert all(r["dates"] == dates for recs in out.values() for r in recs)
    R = {k: np.stack([daily(r) for r in recs]) for k, recs in out.items()}
    idx = os.path.join(OUT, "index_returns.csv")              # from eval_index_benchmark.py (market indices, same timing)
    if os.path.exists(idx):
        t = pd.read_csv(idx)
        assert t.date.tolist() == list(dates)
        R.update({c: t[c].to_numpy()[None] for c in t.columns[1:]})
    return R, dates


def levels(R):
    """Return, volatility, Sharpe and maximum drawdown of every account (mean over a model's accounts)."""
    rows = []
    for k, v in R.items():
        V = np.cumprod(1 + v, 1)
        rows.append(dict(account=k, accounts=len(v), annual_return=float(np.mean(V[:, -1] ** (252 / v.shape[1]) - 1)),
                         volatility=float(np.mean(v.std(1, ddof=1) * np.sqrt(252))), sharpe=float(sharpe(v).mean()),
                         max_drawdown=float(np.mean([np.max(1 - np.r_[1, x] / np.maximum.accumulate(np.r_[1, x]))
                                                     for x in V]))))
    return pd.DataFrame(rows)


def sharpe(R):
    """R (..., T) -> annualised Sharpe ratio, rf = 0, as base_common.performance."""
    return R.mean(-1) / R.std(-1, ddof=1) * np.sqrt(252)


def block_indices(rng, T, L, n):
    starts = rng.integers(0, T, size=(n, -(-T // L)))
    return ((starts[:, :, None] + np.arange(L)) % T).reshape(n, -1)[:, :T]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise-reduced", nargs="*", default=[], choices=list(nr.VARIANTS))
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    R, dates = collect(args.noise_reduced)
    np.savez_compressed(os.path.join(OUT, "returns.npz"), dates=np.array(dates),
                        **{k.replace(" ", "_"): v for k, v in R.items()})
    lv = levels(R)
    lv.to_csv(os.path.join(OUT, "levels.csv"), index=False, float_format="%.4f")
    print(lv.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    names = list(R)
    point = {k: float(sharpe(v).mean()) for k, v in R.items()}
    T = len(dates)
    print(f"Scored period (the \"val\" split of this mode) {dates[0]} to {dates[-1]} ({T} days).")
    print("Sharpe ratio (mean over the accounts): " + ", ".join(f"{k} {v:.3f}" for k, v in point.items()))
    refs = ["Equal weight"] + [k for k in names if k.startswith("S&P 500 (SPY")]
    pairs = [(a, r) for r in refs for a in names if a not in refs and not a.startswith("S&P")]
    pairs += [(a, b) for i, a in enumerate(names) for b in names[i + 1:] if a not in refs and b not in refs and not (a + b).count("S&P")]
    pairs += [("Equal weight", r) for r in refs[1:]]
    rows = []
    for L in BLOCKS:
        rng = np.random.default_rng(SEED)
        boot = {k: np.empty(B) for k in names}
        for lo in range(0, B, 500):
            idx = block_indices(rng, T, L, min(500, B - lo))
            for k, v in R.items():
                boot[k][lo:lo + len(idx)] = sharpe(v[:, idx]).mean(0)           # (n,) mean over the accounts
        for a, b in pairs:
            d = boot[a] - boot[b]
            rows.append(dict(block=L, model=a, versus=b, difference=point[a] - point[b], se=d.std(ddof=1),
                             ci_low=np.quantile(d, 0.025), ci_high=np.quantile(d, 0.975), p_le_0=(d <= 0).mean()))
        for k in names:
            rows.append(dict(block=L, model=k, versus="(level)", difference=point[k], se=boot[k].std(ddof=1),
                             ci_low=np.quantile(boot[k], 0.025), ci_high=np.quantile(boot[k], 0.975),
                             p_le_0=(boot[k] <= 0).mean()))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "sharpe_bootstrap.csv"), index=False, float_format="%.4f")
    pd.set_option("display.width", 200)
    print(t.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
    print(f"-> {os.path.join(OUT, 'sharpe_bootstrap.csv')}")


if __name__ == "__main__":
    main()
