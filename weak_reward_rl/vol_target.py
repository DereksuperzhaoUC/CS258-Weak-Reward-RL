import gymnasium as gym
import numpy as np

from custom_portfolio_env import MAX_STOCK_WEIGHT, N_STOCKS
from orthogonal_macro import market_features_for

TARGET_VOL = 0.14
ALPHA_MIN = 0.25
VOL_FLOOR = 1e-4
INCREMENT = 0.5 / N_STOCKS


def alpha_series(ds):
    """alpha_t of every decision day of the dataset (rows aligned with ds['dates'])."""
    sigma = market_features_for(ds)[:, 2] * np.sqrt(252)
    return np.clip(TARGET_VOL / np.maximum(sigma, VOL_FLOOR), ALPHA_MIN, 1.0), sigma


def project_capped_sum(x, total, cap=MAX_STOCK_WEIGHT, iters=200):
    """Euclidean projection of x onto {0 <= w_i <= cap, sum w = total} (needs 0 <= total <= cap * len(x)):
    w = clip(x - tau, 0, cap), tau found by bisection; the last rounding error goes to a weight inside its bounds."""
    x = np.asarray(x, np.float64)
    lo, hi = x.min() - cap - 1.0, x.max() + 1.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if np.clip(x - mid, 0.0, cap).sum() > total:
            lo = mid
        else:
            hi = mid
    w = np.clip(x - 0.5 * (lo + hi), 0.0, cap)
    room = np.minimum(w, cap - w)
    k = int(np.argmax(room))
    w[k] = np.clip(w[k] + (total - w.sum()), 0.0, cap)
    return w


class VolTargetDiscreteWrapper(gym.Wrapper):
    def __init__(self, env, alpha, first_row, increment=INCREMENT, extra_turnover_penalty=0.0):
        super().__init__(env)
        self.alpha, self.first_row = np.asarray(alpha, np.float64), int(first_row)
        self.increments = np.array([-1.0, 0.0, 1.0]) * float(increment)
        self.extra_turnover_penalty = float(extra_turnover_penalty)
        self.action_space = gym.spaces.MultiDiscrete([3] * N_STOCKS)
        n = env.observation_space.shape[0] + 1
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n,), np.float32)

    def current_alpha(self):
        base = self.env.unwrapped
        return float(self.alpha[self.first_row + min(base.step_idx, len(base.features) - 1)])

    def _obs(self, obs):
        return np.concatenate([np.asarray(obs, np.float32), [np.float32(self.current_alpha())]])

    def target(self, action):
        held = np.array(self.env.unwrapped.w_held, np.float64)
        alpha = self.current_alpha()
        idx = np.asarray(action, np.int64).reshape(N_STOCKS)
        w = np.clip(held[1:] + self.increments[idx], 0.0, MAX_STOCK_WEIGHT)
        if w.sum() > alpha:
            w = project_capped_sum(w, alpha)
            return np.concatenate([[1.0 - alpha], w])
        return np.concatenate([[max(1.0 - w.sum(), 0.0)], w])

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._obs(obs), info

    def step(self, action):
        alpha = self.current_alpha()
        target = self.target(action)
        obs, reward, terminated, truncated, info = self.env.step(target)
        if self.extra_turnover_penalty:
            reward = reward - self.extra_turnover_penalty * info["turnover"]
        info["alpha"] = alpha
        return self._obs(obs), reward, terminated, truncated, info
