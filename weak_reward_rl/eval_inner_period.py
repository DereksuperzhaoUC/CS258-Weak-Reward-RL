import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from base_common import FROZEN, RESULTS, TURNOVER_PENALTY, full_metrics, run_policy, split_dates, time_split_dataset
from custom_portfolio_env import CustomPortfolioEnv
from train_baselines import EQUAL, METRICS, score_setup
from universe import INNER
import train_orthogonal_macro_ppo as step1

SEEDS = [42, 100, 2024]


def main():
    assert INNER, "run with WRR_INNER=1"
    ds, _ = time_split_dataset()
    market = step1.market_features_for(ds)
    rows, check = [], []

    def add(model, per_seed):
        for s, m in per_seed:
            rows.append(dict(model=model, seed=str(s), **m))
        if per_seed:
            v = [m for _, m in per_seed]
            rows.append(dict(model=model, seed="mean", **{k: float(np.mean([x[k] for x in v])) for k in METRICS}))
            rows.append(dict(model=model, seed="sd", **{k: float(np.std([x[k] for x in v], ddof=1)) for k in METRICS}))

    add("Multi-Head DQN", score_setup("mhdqn", SEEDS, ds, "static", check)[0])
    add("OrthogonalMacro-PPO, log std -2", step1.score_step1(SEEDS, ds, market, check, -2.0)[0])
    env = CustomPortfolioEnv(block="ppo_base", split="val", dataset=ds, execution=FROZEN["execution"],
                             fee=FROZEN["fee"], turnover_penalty=TURNOVER_PENALTY,
                             max_stock_weight=FROZEN["max_stock_weight"])

    def bh(obs, e):
        w = e.unwrapped.w_drifted
        return EQUAL if w[0] >= 1.0 else w
    for name, pol in ((step1.EW_LABEL, lambda obs, e: EQUAL), (step1.BH_LABEL, bh)):
        rows.append(dict(model=name, seed="-", **full_metrics(run_policy(env, pol))))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(RESULTS, "inner_period_summary.csv"), index=False, float_format="%.6f")
    p = split_dates(ds)
    print(f"Inner period {p['val']['first_decision']} to {p['val']['last_decision']} ({p['val']['days']} days); "
          f"training {p['train']['first_decision']} to {p['train']['last_decision']}. "
          f"max |re-evaluated - logged Sharpe| {max(check):.1e}")
    cols = ["annualized_return_before_fees", "annualized_return", "annualized_volatility", "sharpe_rf0",
            "max_drawdown", "avg_daily_turnover", "avg_cash_weight"]
    pd.set_option("display.width", 220)
    print(t[["model", "seed"] + cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
