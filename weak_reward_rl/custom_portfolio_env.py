import gymnasium as gym
import numpy as np
from gymnasium import spaces

from data_features import get_dataset
from universe import N_STOCKS                     # 200 (sp200), from the price file

ENV_VERSION = "1.0 (frozen 2026-12-07)"
N_ASSETS = N_STOCKS + 1
N_FEATURES = 9
MAX_STOCK_WEIGHT = 3 / N_STOCKS
TIER_WEIGHTS = np.array([0.0, 0.5, 1.0, 2.0]) / N_STOCKS      # discrete long-only tiers 0..3 (units of equity)
TRF_TOL = 1e-10                                                # FinRL's stopping rule


def upper_bounds(max_stock_weight=MAX_STOCK_WEIGHT, n_stocks=N_STOCKS):
    return np.concatenate([[1.0], np.full(n_stocks, float(max_stock_weight))])


def project_to_capped_simplex(logits, max_stock_weight=MAX_STOCK_WEIGHT, tol=1e-12):
    """Exact Euclidean projection of x (..., N + 1) onto {w : 0 <= w <= u, sum(w) = 1}, u = (1, 3/N, ..., 3/N). A
    feasible vector is returned unchanged; the rounding error of the sum goes to the weight with the most room."""
    x = np.asarray(logits, np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("action contains NaN or inf")
    u = np.broadcast_to(upper_bounds(max_stock_weight, x.shape[-1] - 1), x.shape)
    feasible = (np.all(x >= -tol, -1) & np.all(x <= u + tol, -1) & (np.abs(x.sum(-1) - 1.0) <= tol))
    b = np.sort(np.concatenate([x, x - u], -1), -1)                                  # kinks, ascending
    f = np.clip(x[..., None, :] - b[..., :, None], 0.0, u[..., None, :]).sum(-1)    # f at every kink
    j = np.clip((f >= 1.0).sum(-1) - 1, 0, b.shape[-1] - 2)                          # last kink with f >= 1
    t0, t1 = np.take_along_axis(b, j[..., None], -1)[..., 0], np.take_along_axis(b, j[..., None] + 1, -1)[..., 0]
    f0, f1 = np.take_along_axis(f, j[..., None], -1)[..., 0], np.take_along_axis(f, j[..., None] + 1, -1)[..., 0]
    slope = np.where(f0 > f1, (f0 - f1) / np.where(t1 > t0, t1 - t0, 1.0), 1.0)
    tau = np.where((f0 > f1) & (t1 > t0), t0 + (f0 - 1.0) / slope, t0)
    w = np.clip(x - tau[..., None], 0.0, u)
    room = np.minimum(w, u - w)                       # exact sum: the residual goes to the weight with most room
    k = np.argmax(room, -1)[..., None]
    wk = np.take_along_axis(w, k, -1) + (1.0 - w.sum(-1, keepdims=True))
    np.put_along_axis(w, k, np.clip(wk, 0.0, np.take_along_axis(u, k, -1)), -1)
    return np.where(feasible[..., None], np.clip(x, 0.0, u), w)


def compute_trf_finrl(w_target, w_drifted, fee):
    """FinRL's transaction remainder factor mu (the "trf" commission model of PortfolioOptimizationEnv), iterated until
    it changes by at most 1e-10. w: target weights (cash first), w': weights before the trade. Works on batches."""
    w, last = np.asarray(w_target, np.float64), np.asarray(w_drifted, np.float64)
    c = float(fee)
    mu = np.full(w.shape[:-1], 1.0 - 2.0 * c + c ** 2)
    prev = np.ones_like(mu)
    active = np.abs(mu - prev) > TRF_TOL
    while np.any(active):
        new = ((1.0 - c * w[..., 0] - (2.0 * c - c ** 2) * np.maximum(last[..., 1:] - mu[..., None] * w[..., 1:], 0.0)
                .sum(-1)) / (1.0 - c * w[..., 0]))
        prev = np.where(active, mu, prev)
        mu = np.where(active, new, mu)
        active = np.abs(mu - prev) > TRF_TOL
    return mu


def settle(w_target, w_drifted, price_relatives, holding_relatives, fee, turnover_penalty):
    """One holding period for single vectors or batches (..., N + 1). Returns net_return, reward, turnover, mu,
    the weights just before the next fill and the weights at the next decision's close."""
    w = np.asarray(w_target, np.float64)
    mu = compute_trf_finrl(w, w_drifted, fee)
    gross = (w * price_relatives).sum(-1)
    net = mu * gross
    turnover = np.abs(w - w_drifted).sum(-1)
    reward = np.log(net) - turnover_penalty * turnover
    drifted = w * price_relatives / gross[..., None]
    held = w * holding_relatives
    held = held / held.sum(-1, keepdims=True)
    return dict(net_return=net, reward=reward, turnover=turnover, mu=mu, gross_return=gross,
                w_drifted=drifted, w_held=held)


def map_discrete_tiers_to_action(tiers, n_stocks=N_STOCKS):
    """N tiers in {0, 1, 2, 3} -> stock weights {0, 0.5/N, 1/N, 2/N}; scaled down in proportion if they add up to
    more than 1, the remainder in cash. The result (N + 1,) is feasible, so the environment executes it unchanged."""
    tiers = np.asarray(tiers)
    if tiers.shape != (n_stocks,) or not np.all(np.isin(tiers, (0, 1, 2, 3))):
        raise ValueError(f"tiers must be {n_stocks} integers in 0..3")
    s = TIER_WEIGHTS[tiers.astype(int)]
    total = s.sum()
    if total > 1.0:
        s = s / total
    return np.concatenate([[max(1.0 - s.sum(), 0.0)], s])


class CustomPortfolioEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, block="test2024", split="train", execution="next_open", fee=0.0005, turnover_penalty=0.0005,
                 max_stock_weight=MAX_STOCK_WEIGHT, episode_length=None, random_start=False, initial_value=1.0,
                 dataset=None):
        ds = dataset if dataset is not None else get_dataset(execution)
        assert ds["execution"] == execution
        lo, hi = ds["split_index"][(block, split)]
        nxt = min(hi + 1, len(ds["dates"]) - 1)          # state after the last decision (its features end by the
        self.features = ds["features"][lo:nxt + 1]       # period's last price day, so they stay inside the period)
        self.price_relatives = ds["price_relatives"][lo:hi + 1]
        self.holding_relatives = ds["holding_relatives"][lo:hi + 1]
        self.dates = ds["dates"][lo:nxt + 1]
        self.tickers = list(ds["tickers"])
        self.block, self.split, self.execution = block, split, execution
        self.fee, self.turnover_penalty = float(fee), float(turnover_penalty)
        self.max_stock_weight = float(max_stock_weight)
        self.upper = upper_bounds(self.max_stock_weight)
        self.n_steps = hi - lo + 1
        self.episode_length, self.random_start, self.initial_value = episode_length, random_start, initial_value
        self.observation_space = spaces.Box(-np.inf, np.inf, (N_STOCKS * N_FEATURES + N_ASSETS,), np.float32)
        self.action_space = spaces.Box(-np.inf, np.inf, (N_ASSETS,), np.float32)
        self.fingerprint = ds["fingerprint"]
        self._cash = np.concatenate([[1.0], np.zeros(N_STOCKS)])

    # ------------------------------------------------------------------------------------------------ helpers
    project = staticmethod(project_to_capped_simplex)

    def map_discrete_tiers_to_action(self, tiers):
        return map_discrete_tiers_to_action(tiers)

    def _obs(self):
        x = self.features[min(self.step_idx, len(self.features) - 1)].reshape(-1)
        return np.concatenate([x, self.w_held]).astype(np.float32)

    def _info(self):
        return {"date": int(self.dates[min(self.step_idx, len(self.dates) - 1)]), "portfolio_value": self.value,
                "w_held": self.w_held.copy(), "w_drifted": self.w_drifted.copy(), "step_idx": self.step_idx}

    # ------------------------------------------------------------------------------------------------ gymnasium API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        T = self.n_steps if self.episode_length is None else min(int(self.episode_length), self.n_steps)
        if "start" in options:
            start = int(options["start"])
        elif self.random_start:
            start = int(self.np_random.integers(0, self.n_steps - T + 1))
        else:
            start = 0
        self.step_idx, self.end_idx = start, start + T
        self.value = float(self.initial_value)
        self.w_drifted = self._cash.copy()       # weights just before the next fill
        self.w_held = self._cash.copy()          # weights at the decision close (in the state)
        return self._obs(), self._info()

    def step(self, action):
        if self.step_idx >= self.end_idx:
            raise RuntimeError("episode is over; call reset()")
        w = project_to_capped_simplex(action, self.max_stock_weight)
        t = self.step_idx
        s = settle(w, self.w_drifted, self.price_relatives[t], self.holding_relatives[t], self.fee,
                   self.turnover_penalty)
        w_before = self.w_drifted
        self.value *= float(s["net_return"])
        self.w_drifted, self.w_held = s["w_drifted"], s["w_held"]
        self.step_idx += 1
        truncated = self.step_idx >= self.end_idx
        info = self._info()
        info.update(decision_date=int(self.dates[t]), weights=w, w_before_trade=w_before,
                    net_return=float(s["net_return"]), gross_return=float(s["gross_return"]), mu=float(s["mu"]),
                    fee_cost=1.0 - float(s["mu"]), turnover=float(s["turnover"]))
        return self._obs(), float(s["reward"]), False, bool(truncated), info

    def render(self):
        return None
