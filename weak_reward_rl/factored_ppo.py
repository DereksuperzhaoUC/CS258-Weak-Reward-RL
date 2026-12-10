import numpy as np
import torch as th
import torch.nn as nn
from stable_baselines3 import PPO
from torch.nn import functional as F


class FactoredPPO(PPO):
    def _setup_model(self):
        super()._setup_model()
        self.raw_buf = np.zeros((self.n_steps, self.n_envs), np.float32)
        self.noise_buf = np.zeros((self.n_steps, self.n_envs), np.float32)
        self._final_dones = np.zeros(self.n_envs, np.float32)
        dim = self.observation_space.shape[0]
        self.vf_split = nn.Sequential(nn.Linear(dim, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(),
                                      nn.Linear(128, 1)).to(self.device)
        self.vf_split_optimizer = th.optim.Adam(self.vf_split.parameters(), lr=self.lr_schedule(1))
        self.variance_kept, self.reward_variance_kept = [], []

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["raw_buf", "noise_buf", "_final_dones", "vf_split",
                                                  "vf_split_optimizer", "variance_kept", "reward_variance_kept"]

    def _update_info_buffer(self, infos, dones=None):
        """Called after every environment step of a rollout, before the step is stored at rollout_buffer.pos."""
        super()._update_info_buffer(infos, dones)
        pos = self.rollout_buffer.pos
        if pos < self.n_steps:
            self.raw_buf[pos] = [info["raw_reward"] for info in infos]
            self.noise_buf[pos] = [info["market_noise"] for info in infos]
        if dones is not None:
            self._final_dones = np.asarray(dones, np.float32)

    def _split_stream(self):
        """Hedged rewards -> (advantages, returns) of the split head, shape (n_steps, n_envs)."""
        buf = self.rollout_buffer
        rh = self.raw_buf - self.noise_buf
        with th.no_grad():
            v = self.vf_split(th.as_tensor(buf.observations, device=self.device).reshape(-1, buf.observations.shape[-1]))
            v = v.reshape(self.n_steps, self.n_envs).cpu().numpy()
            v_last = self.vf_split(th.as_tensor(self._last_obs, device=self.device)).flatten().cpu().numpy()
        adv, last = np.zeros_like(rh), np.zeros(self.n_envs, np.float32)
        for t in reversed(range(self.n_steps)):
            if t == self.n_steps - 1:
                nonterminal, v_next = 1.0 - self._final_dones, v_last
            else:
                nonterminal, v_next = 1.0 - buf.episode_starts[t + 1], v[t + 1]
            delta = rh[t] + self.gamma * v_next * nonterminal - v[t]
            last = delta + self.gamma * self.gae_lambda * nonterminal * last
            adv[t] = last
        self.reward_variance_kept.append(float(rh.var() / max(self.raw_buf.var(), 1e-30)))
        return adv, adv + v

    def train(self):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)
        buf = self.rollout_buffer
        adv_s, ret_s = self._split_stream()                               # (n_steps, n_envs), before flattening
        self.variance_kept.append(float(adv_s.var() / max(buf.advantages.var(), 1e-30)))
        if not buf.generator_ready:                                       # flatten as RolloutBuffer.get() does
            for name in ("observations", "actions", "values", "log_probs", "advantages", "returns"):
                buf.__dict__[name] = buf.swap_and_flatten(buf.__dict__[name])
            buf.generator_ready = True
        flat = lambda x: th.as_tensor(buf.swap_and_flatten(x[..., None]).reshape(-1), device=self.device)
        adv_s, ret_s = flat(adv_s), flat(ret_s)
        obs_all, act_all = buf.to_torch(buf.observations), buf.to_torch(buf.actions)
        with th.no_grad():                                                # old per-head log-probabilities
            lp = self.policy.get_distribution(obs_all).distribution.log_prob(act_all)
            old_a, old_s = lp[:, 0], lp[:, 1:].sum(1)
            assert th.allclose(old_a + old_s, buf.to_torch(buf.log_probs).flatten(), atol=1e-3)
        n = buf.buffer_size * buf.n_envs
        norm = lambda x: (x - x.mean()) / (x.std() + 1e-8) if len(x) > 1 else x
        pg_losses, value_losses = [], []
        for epoch in range(self.n_epochs):
            perm = np.random.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                data = buf._get_samples(idx)
                ti = th.as_tensor(idx, device=self.device)
                dist = self.policy.get_distribution(data.observations)
                lp = dist.distribution.log_prob(data.actions)
                values = self.policy.predict_values(data.observations).flatten()
                loss_pg = 0.0
                for logp, old, adv in ((lp[:, 0], old_a[ti], data.advantages),
                                       (lp[:, 1:].sum(1), old_s[ti], adv_s[ti])):
                    adv = norm(adv) if self.normalize_advantage else adv
                    ratio = th.exp(logp - old)
                    loss_pg = loss_pg - th.min(adv * ratio, adv * th.clamp(ratio, 1 - clip_range, 1 + clip_range)).mean()
                value_loss = F.mse_loss(data.returns, values)
                entropy_loss = -th.mean(dist.entropy())
                loss = loss_pg + self.ent_coef * entropy_loss + self.vf_coef * value_loss
                self.policy.optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
                split_value_loss = F.mse_loss(self.vf_split(data.observations).flatten(), ret_s[ti])
                self.vf_split_optimizer.zero_grad()
                split_value_loss.backward()
                th.nn.utils.clip_grad_norm_(self.vf_split.parameters(), self.max_grad_norm)
                self.vf_split_optimizer.step()
                pg_losses.append(float(loss_pg))
                value_losses.append(float(value_loss))
            self._n_updates += 1
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/split_advantage_variance_kept", self.variance_kept[-1])
