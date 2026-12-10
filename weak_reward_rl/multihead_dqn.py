import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from custom_portfolio_env import N_FEATURES, N_STOCKS, TIER_WEIGHTS, map_discrete_tiers_to_action

N_TIERS = len(TIER_WEIGHTS)
DEFAULTS = dict(learning_rate=1e-4, buffer_size=100_000, learning_starts=1000, batch_size=256, gamma=0.99,
                target_update_interval=1000, tau=1.0, exploration_fraction=0.3, exploration_initial_eps=1.0,
                exploration_final_eps=0.05, max_grad_norm=10.0, net_arch=(128, 128),
                n_actions=N_TIERS, index_actions=False, demean_stocks=False, network="mlp", device="cpu")
# index_actions=True: the chosen indices go to residual_actions.DiscreteResidualWrapper (3 increments per stock);
# otherwise 4 absolute tiers are mapped to weights here.


class MultiHeadQNet(nn.Module):
    """demean_stocks: subtract, day by day, the mean over the N stocks from each of the 9 stock features (the first N x
    9 inputs) before the shared layers; the other inputs are unchanged."""

    def __init__(self, obs_dim, net_arch=(128, 128), n_heads=N_STOCKS, n_actions=N_TIERS, demean_stocks=False):
        super().__init__()
        self.demean_stocks = demean_stocks
        layers, d = [], obs_dim
        for h in net_arch:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, n_heads * n_actions)
        self.n_heads, self.n_actions = n_heads, n_actions

    def forward(self, x):
        if self.demean_stocks:
            n = N_STOCKS * 9
            s = x[:, :n].reshape(-1, N_STOCKS, 9)
            x = torch.cat([(s - s.mean(1, keepdim=True)).reshape(-1, n), x[:, n:]], -1)
        return self.head(self.body(x)).view(-1, self.n_heads, self.n_actions)


def tiers_to_actions(tiers):
    """(n, N) tiers -> (n, N + 1) environment weights."""
    return np.stack([map_discrete_tiers_to_action(t) for t in np.asarray(tiers)]).astype(np.float32)


class MultiHeadDQN:
    def __init__(self, venv=None, seed=0, obs_dim=N_STOCKS * N_FEATURES + N_STOCKS + 1, **kwargs):
        self.p = {**DEFAULTS, **kwargs}
        self.seed = seed
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.venv = venv
        nets = dict(mlp=lambda: MultiHeadQNet(obs_dim, self.p["net_arch"], n_actions=self.p["n_actions"],
                                  demean_stocks=self.p["demean_stocks"]))
        self.dev = torch.device(self.p["device"])          # "mps" (Apple GPU) only where it was measured faster
        self.q, self.q_target = nets[self.p["network"]]().to(self.dev), nets[self.p["network"]]().to(self.dev)
        self.q_target.load_state_dict(self.q.state_dict())
        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=self.p["learning_rate"])
        self.obs_dim = obs_dim

    def _init_buffer(self):
        """Compact replay buffer: the stock features of a trading day are stored once and shared by all its transitions;
        _batch rebuilds the observations exactly (for N = 200 about 0.2 GB instead of 1.6 GB)."""
        n, d = self.p["buffer_size"], self.obs_dim
        self.n_market = m = min(N_STOCKS * N_FEATURES, d)
        self.market_index, self.n_market_rows = {}, 0
        self.market = np.zeros((4096, m), np.float32)
        self.obs_row = np.zeros(n, np.int64)
        self.next_row = np.zeros(n, np.int64)
        self.obs_rest = np.zeros((n, d - m), np.float32)
        self.next_rest = np.zeros((n, d - m), np.float32)
        self.actions = np.zeros((n, N_STOCKS), np.int64)
        self.rewards = np.zeros(n, np.float32)
        self.terminal = np.zeros(n, np.float32)
        self.ptr = self.size = 0

    def _market_row(self, x):
        key = x[:self.n_market].tobytes()
        i = self.market_index.get(key)
        if i is None:
            i = self.market_index[key] = self.n_market_rows
            if i == len(self.market):
                self.market = np.concatenate([self.market, np.zeros_like(self.market)])
            self.market[i] = x[:self.n_market]
            self.n_market_rows += 1
        return i

    def _batch(self, idx, rows, rest):
        return np.concatenate([self.market[rows[idx]], rest[idx]], 1)

    # ------------------------------------------------------------------------------------------------ acting
    def greedy(self, norm_obs):
        with torch.no_grad():
            return self.q(torch.as_tensor(np.asarray(norm_obs, np.float32), device=self.dev)).argmax(-1).cpu().numpy()

    def to_env_actions(self, idx):
        """(n, N) chosen indices -> what the environment takes."""
        return np.asarray(idx, np.int64) if self.p["index_actions"] else tiers_to_actions(idx)

    def predict(self, obs, deterministic=True):
        """Stable-Baselines3-style predict on normalised observations: the greedy choice per stock."""
        return self.to_env_actions(self.greedy(obs)), None

    def epsilon(self, step, total):
        p = self.p
        frac = min(1.0, step / max(1.0, p["exploration_fraction"] * total))
        return p["exploration_initial_eps"] + frac * (p["exploration_final_eps"] - p["exploration_initial_eps"])

    # ------------------------------------------------------------------------------------------------ learning
    def _store(self, o, a, r, o2, d):
        i = self.ptr
        o, o2 = np.asarray(o, np.float32), np.asarray(o2, np.float32)
        self.obs_row[i], self.obs_rest[i] = self._market_row(o), o[self.n_market:]
        self.next_row[i], self.next_rest[i] = self._market_row(o2), o2[self.n_market:]
        self.actions[i], self.rewards[i], self.terminal[i] = a, r, d
        self.ptr = (self.ptr + 1) % len(self.rewards)
        self.size = min(self.size + 1, len(self.rewards))

    def _train_step(self):
        p = self.p
        idx = self.rng.integers(0, self.size, p["batch_size"])
        dev = self.dev
        o = torch.as_tensor(self.venv.normalize_obs(self._batch(idx, self.obs_row, self.obs_rest)), dtype=torch.float32, device=dev)
        o2 = torch.as_tensor(self.venv.normalize_obs(self._batch(idx, self.next_row, self.next_rest)), dtype=torch.float32,
                             device=dev)
        a = torch.as_tensor(self.actions[idx], device=dev)
        r = torch.as_tensor(self.rewards[idx], device=dev)[:, None]
        d = torch.as_tensor(self.terminal[idx], device=dev)[:, None]
        with torch.no_grad():
            y = r + p["gamma"] * (1.0 - d) * self.q_target(o2).max(-1).values          # (B, N)
        q = self.q(o).gather(-1, a[..., None]).squeeze(-1)
        loss = F.smooth_l1_loss(q, y)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), p["max_grad_norm"])
        self.optimizer.step()

    def _update_target(self):
        """Polyak update with tau (1.0: copy), every target_update_interval environment steps."""
        tau = self.p["tau"]
        with torch.no_grad():
            for t, s in zip(self.q_target.parameters(), self.q.parameters()):
                t.mul_(1.0 - tau).add_(tau * s)

    def learn(self, total_timesteps, validator=None, eval_freq=2500):
        """Train on self.venv (a one-env VecNormalize); validator.evaluate every eval_freq steps, finish at the end."""
        venv, p = self.venv, self.p
        self._init_buffer()
        venv.seed(self.seed)
        obs = venv.reset()
        raw = venv.get_original_obs()
        for step in range(1, total_timesteps + 1):
            tiers = self.greedy(obs)[0]
            explore = self.rng.random(N_STOCKS) < self.epsilon(step - 1, total_timesteps)
            tiers = np.where(explore, self.rng.integers(0, p["n_actions"], N_STOCKS), tiers)
            obs, rewards, dones, infos = venv.step(self.to_env_actions(tiers[None]))
            if dones[0]:
                raw_next = venv.unnormalize_obs(infos[0]["terminal_observation"])
                terminal = float(not infos[0].get("TimeLimit.truncated", False))
            else:
                raw_next, terminal = venv.get_original_obs()[0], 0.0
            self._store(raw[0], tiers, rewards[0], raw_next, terminal)
            raw = venv.get_original_obs()
            if step > p["learning_starts"]:
                self._train_step()
            if step % p["target_update_interval"] == 0:
                self._update_target()
            if validator is not None:
                validator.step(self, step, eval_freq)
        if validator is not None:
            validator.finish(self, total_timesteps)
        return self

    # ------------------------------------------------------------------------------------------------ files
    def save(self, path):
        torch.save({"state_dict": {k: v.cpu() for k, v in self.q.state_dict().items()}, "params": self.p, "seed": self.seed, "obs_dim": self.obs_dim},
                   path)

    @classmethod
    def load(cls, path):
        ckpt = torch.load(path, weights_only=False, map_location="cpu")
        params = dict(ckpt["params"], device="cpu")                                # evaluated on the CPU
        model = cls(seed=ckpt["seed"], obs_dim=ckpt.get("obs_dim", 271), **params)   # default for files saved without obs_dim
        model.q.load_state_dict(ckpt["state_dict"])
        return model
