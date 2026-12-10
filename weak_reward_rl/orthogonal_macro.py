import gymnasium as gym
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from stable_baselines3.common.policies import ActorCriticPolicy

from residual_actions import step_vector
from custom_portfolio_env import N_ASSETS, N_FEATURES, N_STOCKS
from data_features import load_price_frame, wide

N_MARKET = N_STOCKS * N_FEATURES            # N x 9 stock features
BASE_OBS = N_MARKET + N_ASSETS              # + N + 1 weights
MACRO = ("mkt_mom_20d", "mkt_mom_60d", "mkt_vol_20d", "mkt_breadth_20d", "port_drawdown", "cash_ratio")
OBS_DIM = BASE_OBS + len(MACRO)             # + 6 market and account inputs
ALPHA_SCALE = 4.0
TARGET_STEP = 0.05


# ---------------------------------------------------------------------------------------------- macro features
def market_features(close):
    """(T, N) adjusted closes -> (T, 4): momentum 20 / 60 days, volatility 20 days and breadth 20 days of the
    equal-weight index. Row t uses closes up to t only (NaN where the window is not full)."""
    close = np.asarray(close, np.float64)
    r = np.full(len(close), np.nan)
    r[1:] = (close[1:] / close[:-1] - 1.0).mean(1)                       # equal-weight index, daily
    R = pd.Series(r)
    growth = (1.0 + R).cumprod()
    mom = lambda k: (growth / growth.shift(k) - 1.0).to_numpy()
    vol = R.rolling(20).std().to_numpy()
    breadth = (close > pd.DataFrame(close).rolling(20).mean().to_numpy()).mean(1)
    breadth[:19] = np.nan
    return np.stack([mom(20), mom(60), vol, breadth], 1)


def market_features_for(ds):
    """Market features of every decision day of the dataset (rows aligned with ds['dates'])."""
    df = load_price_frame()
    C = wide(df, "close", list(ds["tickers"]))
    F = market_features(C.to_numpy())
    index = {int(d.strftime("%Y%m%d")): i for i, d in enumerate(C.index)}
    out = F[[index[int(d)] for d in ds["dates"]]]
    assert np.isfinite(out).all()
    return out


class MacroRegimeObsWrapper(gym.Wrapper):
    """Appends the 6 inputs of the share and tilt heads to the observation: index momentum 20 / 60 days, index
    volatility 20 days, breadth, account drawdown and cash weight."""

    def __init__(self, env, market, first_row):
        super().__init__(env)
        self.market, self.first_row = market, int(first_row)        # market: rows of the dataset, first_row: split
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.v_close = self.peak = 1.0

    def _extend(self, obs):
        base = self.env.unwrapped
        row = self.first_row + min(base.step_idx, len(base.features) - 1)
        dd = 1.0 - self.v_close / self.peak
        extra = np.concatenate([self.market[row], [dd, base.w_held[0]]]).astype(np.float32)
        return np.concatenate([np.asarray(obs, np.float32), extra])

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.v_close = self.peak = float(self.env.unwrapped.value)
        return self._extend(obs), info

    def step(self, action):
        base = self.env.unwrapped
        v_fill = base.value                                          # value at the fill (open), before the trade
        obs, reward, terminated, truncated, info = self.env.step(action)
        t = base.step_idx - 1                                         # the decision just settled
        w = np.asarray(info["weights"], np.float64)
        self.v_close = v_fill * info["mu"] * float(w @ base.holding_relatives[t])   # value at the next decision close
        self.peak = max(self.peak, self.v_close)
        return self._extend(obs), reward, terminated, truncated, info


class HierarchicalTargetWrapper(gym.Wrapper):
    """Share-split action: stock share alpha and split p -> target [1 - alpha, alpha p], reached by the daily step (1.35
    / N per stock, 0.05 for cash); adds the training-only turnover cost."""

    def __init__(self, env, step=TARGET_STEP, extra_turnover_penalty=0.0):
        super().__init__(env)
        self.step_size, self.extra_turnover_penalty = float(step), float(extra_turnover_penalty)
        self.step_vec = step_vector(self.step_size)          # stocks 1.35 / N, cash 0.05
        self.action_space = gym.spaces.Box(-1.0, 1.0, (N_ASSETS,), np.float32)

    @staticmethod
    def target_weights(action):
        a = np.clip(np.asarray(action, np.float64), -1.0, 1.0)
        alpha = 1.0 / (1.0 + np.exp(-ALPHA_SCALE * a[0]))
        e = np.exp(a[1:] - a[1:].max())
        return np.concatenate([[1.0 - alpha], alpha * e / e.sum()])

    def step(self, action):
        held = np.array(self.env.unwrapped.w_held, np.float64)
        target = self.target_weights(action)
        raw = held + np.clip(target - held, -self.step_vec, self.step_vec)
        obs, reward, terminated, truncated, info = self.env.step(raw)
        if self.extra_turnover_penalty:
            reward = reward - self.extra_turnover_penalty * info["turnover"]
        info["alpha_target"] = 1.0 - target[0]
        return obs, reward, terminated, truncated, info


# ---------------------------------------------------------------------------------------------- policy
class OrthogonalExtractor(nn.Module):
    """forward_actor -> the N + 1 mean actions (share and split); forward_critic -> 128 latent numbers for the value
    head."""

    def __init__(self, features_dim=OBS_DIM):
        super().__init__()
        assert features_dim == OBS_DIM
        self.latent_dim_pi, self.latent_dim_vf = N_ASSETS, 128
        self.macro = nn.Sequential(nn.Linear(len(MACRO), 16), nn.Tanh(), nn.Linear(16, 1))
        self.stock = nn.Sequential(nn.Linear(N_FEATURES, 24), nn.LayerNorm(24), nn.GELU(), nn.Linear(24, 1))
        self.critic = nn.Sequential(nn.Linear(features_dim, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh())

    def forward_actor(self, f):
        mu_alpha = self.macro(f[:, BASE_OBS:OBS_DIM])                          # macro features only
        x = f[:, :N_MARKET].reshape(-1, N_STOCKS, N_FEATURES)                  # stock features only
        x = x - x.mean(1, keepdim=True)                                          # demeaned across the stocks
        mu_s = self.stock(x).squeeze(-1)
        return torch.cat([mu_alpha, mu_s], -1)

    def forward_critic(self, f):
        return self.critic(f)

    def forward(self, f):
        return self.forward_actor(f), self.forward_critic(f)


class OrthogonalMacroPolicy(ActorCriticPolicy):
    """ActorCriticPolicy with the orthogonal actor; separate feature extractors for actor and critic; the actor's
    output layers start small (gain 0.01, as Stable-Baselines3 initialises its action layer), so the first actions
    are near alpha = 0.5 and equal stock weights."""

    def __init__(self, *args, **kwargs):
        kwargs["share_features_extractor"] = False
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self):
        self.mlp_extractor = OrthogonalExtractor(self.features_dim)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net = nn.Identity()                                 # the extractor already outputs the means
        for layer in (self.mlp_extractor.macro[-1], self.mlp_extractor.stock[-1]):
            nn.init.orthogonal_(layer.weight, gain=0.01)
            nn.init.zeros_(layer.bias)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


def actor_parameters(policy):
    m = policy.mlp_extractor
    return sum(p.numel() for p in list(m.macro.parameters()) + list(m.stock.parameters())) + policy.log_std.numel()
