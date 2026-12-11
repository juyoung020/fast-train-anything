#!/usr/bin/env python3
"""CartPole-v1 + PPO in numpy, written object-oriented: env class with reset()/step(), policy class holding
its weights as attributes, an Adam optimizer class updating parameters in place, a rollout buffer object,
an agent with act()/update() and a runner with collect().

Every random draw comes from np.random.default_rng(seed) generators stored on the objects:
env.rng (resets), agent.rng (weights init, action sampling, minibatch permutations).

Usage: python train.py --seed 0 --iters 150 [--log-csv run.csv]
"""
import argparse
import csv
import math
import time

import numpy as np

GRAVITY, MASSCART, MASSPOLE, LENGTH, FORCE_MAG, TAU = 9.8, 1.0, 0.1, 0.5, 10.0, 0.02
TOTAL_MASS = MASSCART + MASSPOLE
POLEMASS_LENGTH = MASSPOLE * LENGTH
THETA_LIMIT = 12 * 2 * math.pi / 360
X_LIMIT = 2.4
MAX_STEPS = 500
OBS_DIM = 4
N_ACT = 2


class CartPoleVecEnv:
    def __init__(self, n_env, seed):
        self.n_env = n_env
        self.rng = np.random.default_rng(seed + 1000)
        self.state = np.zeros((n_env, OBS_DIM))
        self.t = np.zeros(n_env, np.int64)
        self.ep_ret = np.zeros(n_env, np.float32)

    def reset(self):
        self.state = self.rng.uniform(-0.05, 0.05, size=(self.n_env, OBS_DIM))
        self.t[:] = 0
        return self.state.astype(np.float32)

    def _dynamics(self, action):
        x, x_dot, theta, theta_dot = self.state.T
        force = np.where(action == 1, FORCE_MAG, -FORCE_MAG)
        costheta, sintheta = np.cos(theta), np.sin(theta)
        temp = (force + POLEMASS_LENGTH * theta_dot ** 2 * sintheta) / TOTAL_MASS
        thetaacc = (GRAVITY * sintheta - costheta * temp) / (LENGTH * (4.0 / 3.0 - MASSPOLE * costheta ** 2 / TOTAL_MASS))
        xacc = temp - POLEMASS_LENGTH * thetaacc * costheta / TOTAL_MASS
        return np.stack([x + TAU * x_dot, x_dot + TAU * xacc, theta + TAU * theta_dot, theta_dot + TAU * thetaacc], axis=1)

    def step(self, action):
        """-> obs [n,4] f32, reward [n] f32, done [n] bool, finished episode returns (auto-reset)."""
        self.state = self._dynamics(action)
        self.t += 1
        done = (np.abs(self.state[:, 0]) > X_LIMIT) | (np.abs(self.state[:, 2]) > THETA_LIMIT) | (self.t >= MAX_STEPS)
        reward = np.ones(self.n_env, np.float32)
        self.ep_ret += reward
        finished = [float(r) for r in self.ep_ret[done]]
        k = int(done.sum())
        if k:
            self.state[done] = self.rng.uniform(-0.05, 0.05, size=(k, OBS_DIM))
            self.t[done] = 0
            self.ep_ret[done] = 0.0
        return self.state.astype(np.float32), reward, done, finished


class MLP:
    """tanh MLP in -> hidden -> hidden -> out, weights as attributes (PyTorch nn.Linear default init)."""

    def __init__(self, n_in, hidden, n_out, rng):
        def lin(i, o):
            b = 1.0 / math.sqrt(i)
            return rng.uniform(-b, b, size=(i, o)).astype(np.float32), rng.uniform(-b, b, size=o).astype(np.float32)
        self.w1, self.b1 = lin(n_in, hidden)
        self.w2, self.b2 = lin(hidden, hidden)
        self.w3, self.b3 = lin(hidden, n_out)

    def params(self):
        return [self.w1, self.b1, self.w2, self.b2, self.w3, self.b3]

    def forward(self, x):
        h1 = np.tanh(x @ self.w1 + self.b1)
        h2 = np.tanh(h1 @ self.w2 + self.b2)
        return h2 @ self.w3 + self.b3, (x, h1, h2)

    def backward(self, cache, dout):
        x, h1, h2 = cache
        dz2 = (dout @ self.w3.T) * (1 - h2 * h2)
        dz1 = (dz2 @ self.w2.T) * (1 - h1 * h1)
        return [x.T @ dz1, dz1.sum(0), h1.T @ dz2, dz2.sum(0), h2.T @ dout, dout.sum(0)]


class Adam:
    def __init__(self, params, lr, eps=1e-5, b1=0.9, b2=0.999):
        self.params = params
        self.lr, self.eps, self.b1, self.b2 = lr, eps, b1, b2
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.n = 0

    def step(self, grads):
        self.n += 1
        bc1, bc2 = 1 - self.b1 ** self.n, 1 - self.b2 ** self.n
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            p -= (self.lr / bc1) * m / (np.sqrt(v) / math.sqrt(bc2) + self.eps)


class RolloutBuffer:
    def __init__(self, t_len, n_env):
        self.obs = np.zeros((t_len, n_env, OBS_DIM), np.float32)
        self.actions = np.zeros((t_len, n_env), np.int64)
        self.logprobs = np.zeros((t_len, n_env), np.float32)
        self.values = np.zeros((t_len + 1, n_env), np.float32)
        self.rewards = np.zeros((t_len, n_env), np.float32)
        self.dones = np.zeros((t_len, n_env), np.float32)


def log_softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


class PPOAgent:
    def __init__(self, hidden, lr, seed, clip=0.2, ent_coef=0.01, vf_coef=0.5, gamma=0.99, lam=0.95, epochs=4, n_mb=4):
        self.rng = np.random.default_rng(seed)
        self.actor = MLP(OBS_DIM, hidden, N_ACT, self.rng)
        self.critic = MLP(OBS_DIM, hidden, 1, self.rng)
        self.opt = Adam(self.actor.params() + self.critic.params(), lr)
        self.clip, self.ent_coef, self.vf_coef, self.gamma, self.lam = clip, ent_coef, vf_coef, gamma, lam
        self.epochs, self.n_mb = epochs, n_mb

    def act(self, obs):
        logits, _ = self.actor.forward(obs)
        value, _ = self.critic.forward(obs)
        logp_all = log_softmax(logits)
        u = self.rng.random(len(obs))
        action = np.minimum((u[:, None] >= np.cumsum(np.exp(logp_all), axis=1)).sum(1), N_ACT - 1)
        return action, logp_all[np.arange(len(obs)), action], value[:, 0]

    def value(self, obs):
        return self.critic.forward(obs)[0][:, 0]

    def advantages(self, buf):
        T = buf.rewards.shape[0]
        adv = np.zeros_like(buf.rewards)
        last = np.zeros(buf.rewards.shape[1], np.float32)
        for t in reversed(range(T)):
            nonterminal = 1.0 - buf.dones[t]
            delta = buf.rewards[t] + self.gamma * buf.values[t + 1] * nonterminal - buf.values[t]
            last = delta + self.gamma * self.lam * nonterminal * last
            adv[t] = last
        return adv, adv + buf.values[:T]

    def loss_grads(self, obs, act, old_logp, adv, ret):
        m = len(obs)
        logits, ac = self.actor.forward(obs)
        v, cc = self.critic.forward(obs)
        v = v[:, 0]
        logp_all = log_softmax(logits)
        probs = np.exp(logp_all)
        newlogp = logp_all[np.arange(m), act]
        entropy = -(probs * logp_all).sum(1)
        ratio = np.exp(newlogp - old_logp)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        pg1, pg2 = -adv * ratio, -adv * np.clip(ratio, 1 - self.clip, 1 + self.clip)
        inside = (ratio > 1 - self.clip) & (ratio < 1 + self.clip)
        dratio = np.where(pg1 >= pg2, -adv, -adv * inside) / m
        onehot = np.zeros_like(logits)
        onehot[np.arange(m), act] = 1.0
        dlogits = (dratio * ratio)[:, None] * (onehot - probs)
        dlogits += (-self.ent_coef / m) * (-probs * (logp_all + entropy[:, None]))
        dv = (self.vf_coef / m) * (v - ret)
        grads = self.actor.backward(ac, dlogits.astype(np.float32)) + self.critic.backward(cc, dv[:, None].astype(np.float32))
        loss = np.maximum(pg1, pg2).mean() - self.ent_coef * entropy.mean() + self.vf_coef * 0.5 * ((v - ret) ** 2).mean()
        return float(loss), grads

    def update(self, buf, lr):
        self.opt.lr = lr
        adv, ret = self.advantages(buf)
        b = buf.actions.size
        obs, act, logp = buf.obs.reshape(b, OBS_DIM), buf.actions.reshape(b), buf.logprobs.reshape(b)
        adv, ret = adv.reshape(b), ret.reshape(b)
        mb = b // self.n_mb
        loss = 0.0
        for _ in range(self.epochs):
            perm = self.rng.permutation(b)
            for s in range(0, b, mb):
                i = perm[s:s + mb]
                loss, grads = self.loss_grads(obs[i], act[i], logp[i], adv[i], ret[i])
                norm = math.sqrt(sum(float((g * g).sum()) for g in grads))
                scale = min(0.5 / (norm + 1e-6), 1.0)
                self.opt.step([g * np.float32(scale) for g in grads])
        return loss


class Runner:
    def __init__(self, env, agent, t_len):
        self.env, self.agent, self.t_len = env, agent, t_len
        self.obs = env.reset()

    def collect(self):
        buf = RolloutBuffer(self.t_len, self.env.n_env)
        finished = []
        for t in range(self.t_len):
            action, logp, value = self.agent.act(self.obs)
            next_obs, reward, done, fin = self.env.step(action)
            buf.obs[t], buf.actions[t], buf.logprobs[t], buf.values[t] = self.obs, action, logp, value
            buf.rewards[t], buf.dones[t] = reward, done
            finished += fin
            self.obs = next_obs
        buf.values[self.t_len] = self.agent.value(self.obs)
        return buf, finished


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-env", type=int, default=8)
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--t-len", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--log-csv", default=None)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    env = CartPoleVecEnv(a.n_env, a.seed)
    agent = PPOAgent(a.hidden, a.lr, a.seed)
    runner = Runner(env, agent, a.t_len)
    log = None
    if a.log_csv:
        f = open(a.log_csv, "w", newline="")
        log = csv.writer(f)
        log.writerow(["iter", "global_step", "episodic_return", "episodes", "loss", "lr", "sps"])
    t0 = time.perf_counter()
    for it in range(1, a.iters + 1):
        lr = a.lr * (1.0 - (it - 1.0) / a.iters)
        buf, finished = runner.collect()
        loss = agent.update(buf, lr)
        step = it * a.n_env * a.t_len
        sps = step / (time.perf_counter() - t0)
        ret = float(np.mean(finished)) if finished else float("nan")
        if log:
            log.writerow([it, step, f"{ret:.4f}", len(finished), f"{loss:.6g}", f"{lr:.6g}", f"{sps:.1f}"])
            f.flush()
        if not a.quiet and (it % 10 == 0 or it == 1):
            print(f"iter={it} global_step={step} episodic_return={ret:.2f} loss={loss:.4f} sps={sps:.0f}", flush=True)
    if log:
        f.close()


if __name__ == "__main__":
    main()
