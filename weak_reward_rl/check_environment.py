import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")

from custom_portfolio_env import (MAX_STOCK_WEIGHT, N_ASSETS, N_STOCKS, TIER_WEIGHTS, CustomPortfolioEnv,
                                  compute_trf_finrl, map_discrete_tiers_to_action, project_to_capped_simplex, settle)
from data_features import build_dataset, check_no_lookahead, get_dataset, load_price_frame

DS = get_dataset("next_open")
BLOCK, SPLIT = "test2024", "train"
U = np.concatenate([[1.0], np.full(N_STOCKS, MAX_STOCK_WEIGHT)])
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))


def run(env, policy, seed=0, options=None):
    obs, info = env.reset(seed=seed, options=options)
    out = dict(obs=[obs], rewards=[], infos=[])
    done = False
    while not done:
        obs, r, term, trunc, info = env.step(policy(obs))
        out["obs"].append(obs); out["rewards"].append(r); out["infos"].append(info)
        done = term or trunc
    return out


def finrl_trf_literal(weights, last_weights, c):
    """FinRL PortfolioOptimizationEnv.step, "trf" branch, copied line by line."""
    last_mu = 1
    mu = 1 - 2 * c + c ** 2
    while abs(mu - last_mu) > 1e-10:
        last_mu = mu
        mu = (1 - c * weights[0] - (2 * c - c ** 2) * np.sum(np.maximum(last_weights[1:] - mu * weights[1:], 0))) / (
            1 - c * weights[0])
    return mu


# 1. all cash ---------------------------------------------------------------------------------------------------
env = CustomPortfolioEnv(BLOCK, SPLIT, dataset=DS)
cash = np.concatenate([[1.0], np.zeros(N_STOCKS)])
r = run(env, lambda o: cash)
turn = [i["turnover"] for i in r["infos"]]
check("1. all cash: value exactly 1, turnover and reward exactly 0",
      env.value == 1.0 and max(turn) == 0.0 and max(np.abs(r["rewards"])) == 0.0,
      f"{len(turn)} days, final value {env.value!r}, max turnover {max(turn)}, max |reward| {max(np.abs(r['rewards']))}")

# 2. equal weights ----------------------------------------------------------------------------------------------
eq = np.concatenate([[0.0], np.full(N_STOCKS, 1.0 / N_STOCKS)])
r = run(env, lambda o: eq)
fees = np.array([i["fee_cost"] for i in r["infos"]])
turn = np.array([i["turnover"] for i in r["infos"]])
literal = [finrl_trf_literal(i["weights"], i["w_before_trade"], env.fee) for i in r["infos"]]
mu_err = np.max(np.abs(np.array(literal) - (1 - fees)))
targets_ok = all(np.array_equal(i["weights"], np.clip(eq, 0, U)) for i in r["infos"])
check("2. equal weights: runs, rebalancing fee > 0 but small, mu = FinRL's loop",
      targets_ok and np.all(fees[1:] > 0) and fees[1:].mean() < 1e-4 and np.isfinite(env.value) and mu_err < 1e-15
      and abs(turn[0] - 2.0) < 1e-12,
      f"first fill turnover {turn[0]:.3f} (cash -> stocks), then mean turnover {turn[1:].mean():.4f}/day and fee "
      f"{1e4 * fees[1:].mean():.3f} bp/day; final value {env.value:.3f}; max |mu - FinRL loop| {mu_err:.1e}")

# 3. discrete tiers ---------------------------------------------------------------------------------------------
rng = np.random.default_rng(1)
tier_sets = [np.zeros(N_STOCKS, int), np.full(N_STOCKS, 3), np.full(N_STOCKS, 2)] + \
            [rng.integers(0, 4, N_STOCKS) for _ in range(300)]
feasible = unchanged = True
for t in tier_sets:
    w = map_discrete_tiers_to_action(t)
    s = TIER_WEIGHTS[t]
    s = s / s.sum() if s.sum() > 1 else s
    expect = np.concatenate([[max(1 - s.sum(), 0.0)], s])
    feasible &= bool(np.all(w >= 0) and np.all(w <= U) and abs(w.sum() - 1) < 1e-12 and np.allclose(w, expect, 0, 1e-15))
    unchanged &= bool(np.array_equal(project_to_capped_simplex(w), w))
all3 = map_discrete_tiers_to_action(np.full(N_STOCKS, 3))
envA = CustomPortfolioEnv(BLOCK, "val_select", dataset=DS)
envB = CustomPortfolioEnv(BLOCK, "val_select", dataset=DS)
oA, _ = envA.reset(); oB, _ = envB.reset()
same = True
for t in range(envA.n_steps):
    tiers = rng.integers(0, 4, N_STOCKS)
    s = TIER_WEIGHTS[tiers]
    s = s / s.sum() if s.sum() > 1 else s
    oA, rA, _, dA, iA = envA.step(envA.map_discrete_tiers_to_action(tiers))
    oB, rB, _, dB, iB = envB.step(np.concatenate([[1.0 - s.sum()], s]))       # the same weights, built by hand
    same &= bool(np.array_equal(oA, oB) and rA == rB and envA.value == envB.value)
check("3. discrete tiers: feasible, executed unchanged, identical to the continuous action",
      feasible and unchanged and same and np.allclose(all3, np.r_[0.0, np.full(N_STOCKS, 1 / N_STOCKS)], 0, 1e-15),
      f"{len(tier_sets)} tier vectors; {envA.n_steps} lock-step days; all tiers 3 -> 1/27 each, cash {all3[0]:.1e}")

# 4. random policy ----------------------------------------------------------------------------------------------
ok, worst_sum, worst_bound, n_days = True, 0.0, 0.0, 0
for scale, ep_len, start in ((1.0, None, False), (10.0, 126, True), (1e3, 126, True), (0.01, None, False)):
    e = CustomPortfolioEnv(BLOCK, SPLIT, dataset=DS, episode_length=ep_len, random_start=start)
    prng = np.random.default_rng(int(scale * 7) + 3)
    r = run(e, lambda o: prng.normal(0, scale, N_ASSETS).astype(np.float32), seed=5)
    W = np.array([i["weights"] for i in r["infos"]])
    H = np.array([i["w_held"] for i in r["infos"]])
    O = np.array(r["obs"])
    ok &= bool(np.isfinite(O).all() and np.isfinite(r["rewards"]).all() and np.isfinite(W).all()
               and O.dtype == np.float32 and O.shape[1] == 271 and e.value > 0)
    worst_sum = max(worst_sum, np.abs(W.sum(1) - 1).max(), np.abs(H.sum(1) - 1).max())
    worst_bound = max(worst_bound, max(-W.min(), (W - U).max()))
    n_days += len(W)
check("4. random policy: no NaN, weights in bounds and summing to 1, 271 float32 numbers",
      ok and worst_sum < 1e-12 and worst_bound <= 0.0,
      f"{n_days} days over 4 episodes; max |sum - 1| {worst_sum:.1e}; max bound violation {worst_bound:.1e}")

# 5. vectorised replay ------------------------------------------------------------------------------------------
e = CustomPortfolioEnv(BLOCK, SPLIT, dataset=DS, episode_length=126, random_start=True)
prng = np.random.default_rng(11)
r = run(e, lambda o: prng.normal(0, 1, N_ASSETS), seed=2)
start = e.end_idx - 126
Wt = np.array([i["weights"] for i in r["infos"]])
B = 5
w_dr = np.tile(np.r_[1.0, np.zeros(N_STOCKS)], (B, 1))
vals, rew = np.ones(B), []
for k in range(126):
    s = settle(np.tile(Wt[k], (B, 1)), w_dr, np.tile(e.price_relatives[start + k], (B, 1)),
               np.tile(e.holding_relatives[start + k], (B, 1)), e.fee, e.turnover_penalty)
    vals, w_dr = vals * s["net_return"], s["w_drifted"]
    rew.append(s["reward"])
check("5. vectorised settle(): exactly the environment's values",
      np.all(vals == e.value) and np.array_equal(np.array(rew)[:, 0], np.array(r["rewards"])),
      f"batch of {B} x 126 days, max value error {np.abs(vals - e.value).max():.1e}")

# 6. FinRL's original environment -------------------------------------------------------------------------------
import pandas as pd
from finrl_env.env_portfolio_optimization import PortfolioOptimizationEnv

K = 60
a, _ = DS["split_index"][(BLOCK, SPLIT)]
rel = DS["price_relatives"][a:a + K, 1:]
prices = np.vstack([np.ones(N_STOCKS), np.cumprod(rel, 0)])                         # (K+1, N) valuation prices
tics = [f"S{i:02d}" for i in range(N_STOCKS)]                                          # sorted = our order
dates = pd.bdate_range("2000-01-03", periods=K + 1).strftime("%Y-%m-%d")
df = pd.DataFrame({"date": np.repeat(dates, N_STOCKS), "tic": np.tile(tics, K + 1), "f": 0.0,
                   "price": prices.reshape(-1)})
fin = PortfolioOptimizationEnv(df, initial_amount=1.0, normalize_df=None, comission_fee_model="trf",
                               comission_fee_pct=0.0005, features=["f"], valuation_feature="price", time_window=1)
fin.reset()
prng = np.random.default_rng(5)
w_dr, v, mus, vals = np.r_[1.0, np.zeros(N_STOCKS)], 1.0, [], []
for k in range(K):
    w = project_to_capped_simplex(prng.normal(0, 1, N_ASSETS))
    _, _, _, info = fin.step(w.astype(np.float32))
    s = settle(w, w_dr, DS["price_relatives"][a + k], DS["holding_relatives"][a + k], 0.0005, 0.0)
    w_dr, v = s["w_drifted"], v * float(s["net_return"])
    mus.append((info["trf_mu"], float(s["mu"]))); vals.append((fin._portfolio_value, v))
mus, vals = np.array(mus), np.array(vals)
check("6. same settlement as FinRL's PortfolioOptimizationEnv (trf, 5 bp)",
      np.abs(mus[:, 0] - mus[:, 1]).max() < 1e-6 and np.abs(vals[:, 0] / vals[:, 1] - 1).max() < 1e-5,
      f"{K} days; max |mu diff| {np.abs(mus[:, 0] - mus[:, 1]).max():.1e}, max relative value diff "
      f"{np.abs(vals[:, 0] / vals[:, 1] - 1).max():.1e} (FinRL computes in float32)")

# 7. data and API -----------------------------------------------------------------------------------------------
df_prices = load_price_frame()
look = check_no_lookahead(df_prices, build_dataset(df_prices, "next_open"))
from gymnasium.utils.env_checker import check_env
try:
    check_env(CustomPortfolioEnv(BLOCK, SPLIT, dataset=DS, episode_length=126, random_start=True), skip_render_check=True)
    api = True
except Exception as exc:  # report, do not stop the other checks
    api, msg = False, repr(exc)
check("7. no look-ahead in features, relatives and splits; gymnasium env checker", look and api,
      f"dataset fingerprint {DS['fingerprint']}" if api else msg)

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
