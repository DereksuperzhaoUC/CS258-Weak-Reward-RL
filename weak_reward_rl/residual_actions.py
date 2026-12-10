import gymnasium as gym
import numpy as np

from custom_portfolio_env import MAX_STOCK_WEIGHT, N_ASSETS, N_STOCKS

RESIDUAL_STEP = 0.05
REFERENCE_N = 27                                  # the universe the daily step was set for


def step_vector(step=RESIDUAL_STEP):
    """Daily step limits (N + 1,), cash first: step for cash, step x 27 / N = 1.35 / N per stock (0.00675 for N = 200,
    against a cap of 3 / N = 0.015)."""
    return np.concatenate([[step], np.full(N_STOCKS, step * min(1.0, REFERENCE_N / N_STOCKS))])

INCREMENTS = np.array([-0.5, 0.0, 0.5]) / N_STOCKS


class _Residual(gym.Wrapper):
    def __init__(self, env, extra_turnover_penalty=0.0, extra_penalty_invested=0.0):
        super().__init__(env)
        self.extra_turnover_penalty = float(extra_turnover_penalty)
        self.extra_penalty_invested = float(extra_penalty_invested)

    def held(self):
        """w_{t-1}: the N + 1 weights held at the decision close (the last N + 1 numbers of the observation)."""
        return np.array(self.env.unwrapped.w_held, np.float64)

    def target(self, action):
        raise NotImplementedError

    def step(self, action):
        cash_before = self.held()[0]
        target = self.target(action)
        obs, reward, terminated, truncated, info = self.env.step(target)
        extra = self.extra_turnover_penalty + self.extra_penalty_invested * (1.0 - cash_before)
        if extra:
            reward = reward - extra * info["turnover"]
        info["residual_target"] = target
        info["extra_turnover_penalty"] = extra
        return obs, reward, terminated, truncated, info


class ResidualPortfolioWrapper(_Residual):
    def __init__(self, env, step_size=RESIDUAL_STEP, extra_turnover_penalty=0.0, extra_penalty_invested=0.0):
        super().__init__(env, extra_turnover_penalty, extra_penalty_invested)
        self.step_size = float(step_size)
        self.step_vec = step_vector(self.step_size)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (N_ASSETS,), np.float32)

    def target(self, action):
        delta = np.clip(np.asarray(action, np.float64), -1.0, 1.0)
        return np.clip(self.held() + self.step_vec * delta, 0.0, 1.0)


class DiscreteResidualWrapper(_Residual):
    def __init__(self, env, increment=0.5 / N_STOCKS, extra_turnover_penalty=0.0, extra_penalty_invested=0.0):
        super().__init__(env, extra_turnover_penalty, extra_penalty_invested)
        self.increments = np.array([-1.0, 0.0, 1.0]) * float(increment)
        self.action_space = gym.spaces.MultiDiscrete([len(self.increments)] * N_STOCKS)

    def target(self, action):
        idx = np.asarray(action, np.int64).reshape(N_STOCKS)
        w = np.clip(self.held()[1:] + self.increments[idx], 0.0, MAX_STOCK_WEIGHT)
        if w.sum() > 1.0:
            w = w / w.sum()
        return np.concatenate([[max(1.0 - w.sum(), 0.0)], w])
