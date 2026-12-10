import copy
import csv
import os

import numpy as np
import pandas as pd
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize

from custom_portfolio_env import MAX_STOCK_WEIGHT
from data_features import get_dataset
from universe import INNER, RESULTS_ROOT, TEST

RESULTS = RESULTS_ROOT                    # results_sp200/, results_sp200_inner/ or results_sp200_test/
DAYS_PER_YEAR = 252
FRACTIONS = (0.70, 0.15, 0.15)
SPLITS = ("train", "val", "test")
FROZEN = dict(execution="next_open", fee=0.0005, max_stock_weight=MAX_STOCK_WEIGHT)
TURNOVER_PENALTY = 0.0005
TRAIN_EPISODE_DAYS = 252
NORM_KWARGS = dict(norm_obs=True, norm_reward=False, clip_obs=10.0)
EVAL_FREQ = 2_500
SECOND_HALF = 0.5


# ---------------------------------------------------------------------------------------------- data and envs
def time_split_dataset(fractions=FRACTIONS, execution=FROZEN["execution"]):
    """The dataset with three extra splits ("ppo_base", train / val / test) cut at 70% and 85% of the calendar span
    of the decision days. Returns the dataset and the two cut dates."""
    ds = dict(get_dataset(execution))
    dates = pd.to_datetime(ds["dates"].astype(str), format="%Y%m%d")
    span = dates[-1] - dates[0]
    cut1 = dates[0] + span * fractions[0]
    cut2 = dates[0] + span * (fractions[0] + fractions[1])
    if INNER:          # inner split: "val" = the last (cut2 - cut1) of the training period, "test" = everything after it
        cut1, cut2 = cut1 - (cut2 - cut1), cut1
    p0 = pd.to_datetime(ds["price_dates"][:, 0].astype(str), format="%Y%m%d")
    p1 = pd.to_datetime(ds["price_dates"][:, 1].astype(str), format="%Y%m%d")
    member = {"train": p1 < cut1, "val": (p0 >= cut1) & (p1 < cut2), "test": p0 >= cut2}
    index = dict(ds["split_index"])
    for split, m in member.items():
        rows = np.flatnonzero(m)
        assert len(rows) and np.all(np.diff(rows) == 1), split
        index[("ppo_base", split)] = (int(rows[0]), int(rows[-1]))
    for a, b in zip(SPLITS, SPLITS[1:]):                          # no price day shared by two periods
        assert ds["price_dates"][index[("ppo_base", a)][1], 1] < ds["price_dates"][index[("ppo_base", b)][0], 0]
    if TEST:           # the test run: every scoring script's "val" split is the test period; "train" is unchanged
        index[("ppo_base", "val")] = index[("ppo_base", "test")]
    ds["split_index"] = index
    return ds, (cut1.strftime("%Y-%m-%d"), cut2.strftime("%Y-%m-%d"))


def split_dates(ds):
    out = {}
    for s in SPLITS:
        a, b = ds["split_index"][("ppo_base", s)]
        out[s] = dict(first_decision=int(ds["dates"][a]), last_decision=int(ds["dates"][b]), days=b - a + 1)
    return out


def env_config(ds):
    return dict(FROZEN, turnover_penalty=TURNOVER_PENALTY, train_episode_days=TRAIN_EPISODE_DAYS,
                dataset_fingerprint=ds["fingerprint"])


# ---------------------------------------------------------------------------------------------- metrics
def annualized(growth, days):
    return float(growth ** (DAYS_PER_YEAR / days) - 1.0)


def performance(values, turnover, cash, rf_annual=0.0):
    """Metrics of one account. values: portfolio value before the first and after every day (net of fees); turnover: sum
    |w_target - w_before| per day (all N + 1 weights); cash: target cash weight per day."""
    V = np.asarray(values, np.float64)
    r = V[1:] / V[:-1] - 1.0
    T = len(r)
    sd = r.std(ddof=1)
    sharpe = lambda rf: float((r.mean() - rf / DAYS_PER_YEAR) / sd * np.sqrt(DAYS_PER_YEAR)) if sd > 0 else np.nan
    ann = annualized(V[-1] / V[0], T)
    mdd = float(np.max(1.0 - V / np.maximum.accumulate(V)))
    return {"days": T, "cumulative_return": float(V[-1] / V[0] - 1.0), "annualized_return": ann,
            "annualized_volatility": float(sd * np.sqrt(DAYS_PER_YEAR)),
            "sharpe_rf0": sharpe(0.0), "sharpe_rf2pct": sharpe(0.02),
            "max_drawdown": mdd, "calmar": float(ann / mdd) if mdd > 0 else np.nan,
            "avg_daily_turnover": float(np.mean(turnover)), "avg_cash_weight": float(np.mean(cash))}


def full_metrics(rec):
    """performance() plus the annualised return before fees (the same weights, no trf charge) and the fee drag."""
    m = performance(rec["values"], rec["turnover"], rec["cash"])
    gross = annualized(float(np.prod(rec["gross"])), len(rec["gross"]))
    return {**m, "annualized_return_before_fees": gross, "fee_drag": gross - m["annualized_return"]}


def _record(rec, info):
    rec["dates"].append(info["decision_date"])
    rec["values"].append(info["portfolio_value"])
    rec["turnover"].append(info["turnover"])
    rec["cash"].append(float(info["weights"][0]))
    rec["fee"].append(info["fee_cost"])
    rec["gross"].append(info["gross_return"])
    rec["weights"].append(np.asarray(info["weights"], np.float64).copy())


def run_episode(model, venv):
    """Deterministic account over the whole period of a one-env VecEnv (VecNormalize with frozen statistics)."""
    obs = venv.reset()
    rec = dict(dates=[], values=[venv.envs[0].unwrapped.initial_value], turnover=[], cash=[], fee=[], gross=[],
               weights=[])
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, dones, infos = venv.step(action)
        _record(rec, infos[0])
        done = bool(dones[0])
    return rec


def run_policy(env, policy, seed=0):
    """One account over the whole period with a policy (obs, env) -> action on a plain (not normalised) env."""
    obs, info = env.reset(seed=seed)
    rec = dict(dates=[], values=[info["portfolio_value"]], turnover=[], cash=[], fee=[], gross=[], weights=[])
    done = False
    while not done:
        obs, _, terminated, truncated, info = env.step(policy(obs, env))
        _record(rec, info)
        done = terminated or truncated
    return rec


# ---------------------------------------------------------------------------------------------- validation
class Validator:
    """Periodic validation of one training run, used by the Stable-Baselines3 callback below and by the Multi-Head DQN.
    model needs predict(obs, deterministic=True) and save(path); best_name: also keep the best checkpoint under this
    name; ext: file extension of the saved models."""

    def __init__(self, train_venv, val_venv, out_dir, total_timesteps, best_name=None, ext=".zip",
                 save_best_second_half=True):
        self.train_venv, self.val_venv, self.out_dir = train_venv, val_venv, out_dir
        self.total, self.best_name, self.ext = total_timesteps, best_name, ext
        self.save_best_second_half = save_best_second_half
        self.best_all, self.best_half, self.rows = -np.inf, -np.inf, []

    def _save(self, model, name, stats_name):
        model.save(os.path.join(self.out_dir, name + self.ext))
        self.train_venv.save(os.path.join(self.out_dir, stats_name))

    def step(self, model, num_timesteps, eval_freq):
        """Called after every environment step."""
        if num_timesteps % eval_freq == 0:
            self.evaluate(model, num_timesteps)

    def evaluate(self, model, num_timesteps, final=False, checkpoint=""):
        self.val_venv.obs_rms = copy.deepcopy(self.train_venv.obs_rms)      # frozen copy of the training statistics
        m = full_metrics(run_episode(model, self.val_venv))
        progress = num_timesteps / self.total
        s = m["sharpe_rf0"]
        tags = []
        if self.best_name and np.isfinite(s) and s > self.best_all:
            self.best_all = s
            self._save(model, self.best_name, "vec_normalize.pkl")
            tags.append("best")
        if self.save_best_second_half and progress >= SECOND_HALF and np.isfinite(s) and s > self.best_half:
            self.best_half = s
            self._save(model, "best_second_half", "vec_normalize_best_second_half.pkl")
            tags.append("best second half")
        self.rows.append({"timesteps": num_timesteps, "progress": progress, **m, "final": int(final),
                          "checkpoint": checkpoint,
                          "best": int("best" in tags), "best_second_half": int("best second half" in tags)})
        print(f"  step {num_timesteps:>7,}: val Sharpe {s:+.2f}, return {100 * m['annualized_return']:+.1f}%/yr "
              f"(before fees {100 * m['annualized_return_before_fees']:+.1f}), MDD {100 * m['max_drawdown']:.1f}%, "
              f"turnover {m['avg_daily_turnover']:.3f}, cash {m['avg_cash_weight']:.2f}"
              + (f"  <- {', '.join(tags)}" if tags else ""), flush=True)

    def finish(self, model, num_timesteps):
        """The algorithms may update once more after the last periodic validation, so the final model is always
        evaluated again (row final = 1) and saved as last_model with the statistics of that moment."""
        self.evaluate(model, num_timesteps, final=True)
        self._save(model, "last_model", "vec_normalize_last.pkl")
        with open(os.path.join(self.out_dir, "val_log.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            w.writeheader()
            w.writerows(self.rows)


class ValidationCallback(BaseCallback):
    """Stable-Baselines3 callback: Validator.step after every environment step, Validator.finish at the end."""

    def __init__(self, validator, eval_freq):
        super().__init__()
        self.validator, self.eval_freq = validator, eval_freq

    def _on_step(self):
        self.validator.step(self.model, self.num_timesteps, self.eval_freq)
        return True

    def _on_training_end(self):
        self.validator.finish(self.model, self.num_timesteps)
