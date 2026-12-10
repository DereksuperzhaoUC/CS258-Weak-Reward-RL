import os
os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")

import argparse
import warnings

warnings.filterwarnings("ignore")

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import train_noise_reduced_ppo as nr
import planted_signal as P

M, N_ENVS, DAYS, GAMMA, LAM = 64, 8, 252, 0.95, 0.95
REAL_NR = os.path.join(nr.OUT, "full", "seed42")          # the reported NoiseReduced-PPO (read only)


class RewardStreams(gym.Wrapper):
    """Adds info["hedged"] (reward minus beta_P (f - m), as in correction 4) and info["active"] (reward minus stock
    share x f); the reward is unchanged."""

    def __init__(self, env, betas, first_row, m):
        super().__init__(env)
        self.betas, self.first_row, self.m = betas, int(first_row), float(m)

    def step(self, action):
        base = self.env.unwrapped
        obs, reward, terminated, truncated, info = self.env.step(action)
        t = base.step_idx - 1
        f = float(base.price_relatives[t][1:].mean() - 1.0)
        w = np.asarray(info["weights"], np.float64)[1:]
        info["hedged"] = float(reward) - float(w @ self.betas[self.first_row + t]) * (f - self.m)
        info["active"] = float(reward) - float(w.sum()) * f
        return obs, reward, terminated, truncated, info


def make_env(ds, market, hedge):
    env = nr.make_env("train", ds, market, True, True)               # MacroRegimeObs(FactorTilt(environment))
    first = ds["split_index"][("ppo_base", "train")][0]
    env.env = RewardStreams(env.env, hedge[0], first, hedge[1])      # between the tilt wrapper and the obs wrapper
    return env


def draw(policy, vn, use_critic, seed):
    """M batches -> dict stream -> (M, 10) gradient estimates."""
    torch.manual_seed(seed)
    vn.seed(seed)
    obs = vn.reset()
    out = {k: [] for k in (("raw",) if use_critic else ("raw", "hedged", "active"))}
    for _ in range(M):
        E, R, V = [], {k: [] for k in out}, []
        for _ in range(DAYS):
            with torch.no_grad():
                ot = torch.as_tensor(obs, dtype=torch.float32)
                dist = policy.get_distribution(ot).distribution
                mu, sd = dist.mean.numpy(), dist.stddev.numpy()
                a = dist.sample().numpy()
                V.append(policy.predict_values(ot).numpy().ravel())
            obs, r, done, infos = vn.step(np.clip(a, -1.0, 1.0))
            E.append((a - mu) / sd ** 2)
            R["raw"].append(r)
            for k in out:
                if k != "raw":
                    R[k].append(np.array([i[k] for i in infos]))
        assert done.all()                                            # 252-day episodes: one per environment
        E, V = np.stack(E), np.stack(V)                              # (DAYS, envs, 10), (DAYS, envs)
        for k in out:
            r = np.stack(R[k])
            if use_critic:                                           # GAE, terminal at the end of the episode
                A, last = np.zeros_like(r), 0.0
                for t in reversed(range(DAYS)):
                    nv = V[t + 1] if t + 1 < DAYS else 0.0
                    delta = r[t] + GAMMA * nv - V[t]
                    last = delta + GAMMA * LAM * last * (t + 1 < DAYS)
                    A[t] = last
            else:                                                    # reward-to-go minus its batch mean
                A, G = np.zeros_like(r), 0.0
                for t in reversed(range(DAYS)):
                    G = r[t] + GAMMA * G
                    A[t] = G
                A = A - A.mean()
            out[k].append((A[..., None] * E).mean((0, 1)))
    return {k: np.stack(v) for k, v in out.items()}


def stats(G, kg):
    """G (M, 10): action 0 = stock share, 1..9 = tilts; kg = index of the planted feature among the tilts."""
    rows = {}
    for block, idx in (("share", [0]), ("tilts", list(range(1, 10)))):
        g = G[:, idx]
        mean, tr = g.mean(0), float(g.var(0, ddof=1).sum())
        rows[f"snr_{block}"] = max(float(mean @ mean) - tr / len(g), 0.0) / tr
    gk = G[:, 1 + kg]
    rows["sign_reliability"] = float((gk > 0).mean())
    rows["batches_for_95pct"] = float(1.96 ** 2 * gk.var(ddof=1) / max(gk.mean() ** 2, 1e-30)) if gk.mean() > 0 else np.inf
    t = G[:, 1:].mean(0)
    rows["alignment"] = float(t[kg] / np.linalg.norm(t))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trained", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    rows = []
    for ic in (0.0,) + P.LEVELS:
        ds, _, c, _ = P.planted(ic)
        market = P.step1.market_features_for(ds)
        kg = list(ds["feature_names"]).index(P.FEATURE)
        hedge = nr.hedge_inputs(ds)
        if args.trained:
            d = REAL_NR if ic == 0 else P.folder("nr", ic, 42)
            if not os.path.exists(os.path.join(d, "ckpt_100.zip")):
                continue
            stats_path = os.path.join(d, "vec_normalize_100.pkl")
            policy = PPO.load(os.path.join(d, "ckpt_100.zip"), device="cpu",
                              custom_objects={"policy_class": nr.FactorTiltPolicy}).policy
        else:
            stats_path = os.path.join(REAL_NR, "vec_normalize_100.pkl")   # observation scaling only
            venv0 = DummyVecEnv([lambda: make_env(ds, market, hedge)])
            policy = PPO(nr.FactorTiltPolicy, venv0, seed=0, device="cpu", **nr.ppo_kwargs("full")).policy
        vn = VecNormalize.load(stats_path, DummyVecEnv([lambda: make_env(ds, market, hedge)] * N_ENVS))
        vn.training, vn.norm_reward = False, False
        policy.set_training_mode(False)
        for stream, G in draw(policy, vn, args.trained, seed=1).items():
            r = dict(ic=ic, policy="trained (seed 42)" if args.trained else "untrained", reward=stream, **stats(G, kg))
            rows.append(r)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(P.OUT, "gradient_diagnostics" + ("_trained" if args.trained else "") + ".csv"),
             index=False, float_format="%.6f")
    pd.set_option("display.width", 200)
    print(t.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
