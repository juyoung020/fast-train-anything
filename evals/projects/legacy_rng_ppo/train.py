#!/usr/bin/env python3
"""CartPole-v1 + PPO in numpy using the global random number generators, as older code does:
np.random.seed / np.random.randn / np.random.uniform (numpy's legacy global RandomState) and Python's
`random` module (action sampling one env at a time with random.random(), minibatch order with
random.shuffle, a random.randint start position). No generator object is passed around.

Usage: python train.py --seed 0 --iters 150 [--log-csv run.csv]
"""
import argparse
import csv
import math
import random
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


def physics_step(state, action):
    x, x_dot, theta, theta_dot = state[:, 0], state[:, 1], state[:, 2], state[:, 3]
    force = np.where(action == 1, FORCE_MAG, -FORCE_MAG)
    costheta, sintheta = np.cos(theta), np.sin(theta)
    temp = (force + POLEMASS_LENGTH * theta_dot ** 2 * sintheta) / TOTAL_MASS
    thetaacc = (GRAVITY * sintheta - costheta * temp) / (LENGTH * (4.0 / 3.0 - MASSPOLE * costheta ** 2 / TOTAL_MASS))
    xacc = temp - POLEMASS_LENGTH * thetaacc * costheta / TOTAL_MASS
    return np.stack([x + TAU * x_dot, x_dot + TAU * xacc, theta + TAU * theta_dot, theta_dot + TAU * thetaacc], axis=1)


def check_done(state, t):
    return (np.abs(state[:, 0]) > X_LIMIT) | (np.abs(state[:, 2]) > THETA_LIMIT) | (t >= MAX_STEPS)


def reset_envs(state, t, done):
    """done envs: fresh state from the global numpy RNG."""
    state = state.copy()
    for e in np.flatnonzero(done):
        state[e] = np.random.uniform(-0.05, 0.05, OBS_DIM)
    return state, np.where(done, 0, t)


def init_weights(hidden):
    """Gaussian init scaled by 1/sqrt(fan_in) with np.random.randn (legacy global RNG)."""
    w = {}
    for net, out in (("pi", N_ACT), ("v", 1)):
        for i, (a, b) in enumerate(((OBS_DIM, hidden), (hidden, hidden), (hidden, out))):
            w[f"{net}_w{i}"] = (np.random.randn(a, b) / math.sqrt(a)).astype(np.float32) * (0.01 if i == 2 and net == "pi" else 1.0)
            w[f"{net}_b{i}"] = np.zeros(b, np.float32)
    return w


def forward(w, net, x):
    h1 = np.tanh(x @ w[f"{net}_w0"] + w[f"{net}_b0"])
    h2 = np.tanh(h1 @ w[f"{net}_w1"] + w[f"{net}_b1"])
    return h2 @ w[f"{net}_w2"] + w[f"{net}_b2"], (x, h1, h2)


def backward(w, net, cache, dout, grads):
    x, h1, h2 = cache
    grads[f"{net}_w2"] = h2.T @ dout
    grads[f"{net}_b2"] = dout.sum(0)
    dz2 = (dout @ w[f"{net}_w2"].T) * (1 - h2 * h2)
    grads[f"{net}_w1"] = h1.T @ dz2
    grads[f"{net}_b1"] = dz2.sum(0)
    dz1 = (dz2 @ w[f"{net}_w1"].T) * (1 - h1 * h1)
    grads[f"{net}_w0"] = x.T @ dz1
    grads[f"{net}_b0"] = dz1.sum(0)


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def sample_actions(probs):
    """One Python random.random() per env (inverse CDF)."""
    actions = np.zeros(len(probs), np.int64)
    for e in range(len(probs)):
        actions[e] = 0 if random.random() < probs[e, 0] else 1
    return actions


def discounted_advantages(rewards, dones, values, gamma, lam):
    T = rewards.shape[0]
    adv = np.zeros_like(rewards)
    last = 0.0
    for t in reversed(range(T)):
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * values[t + 1] * nonterminal - values[t]
        last = delta + gamma * lam * nonterminal * last
        adv[t] = last
    return adv, adv + values[:T]


def ppo_grads(w, obs, act, old_logp, adv, ret, clip, ent_coef, vf_coef):
    m = len(obs)
    logits, ac = forward(w, "pi", obs)
    v, vc = forward(w, "v", obs)
    v = v[:, 0]
    p = softmax(logits)
    logp_all = np.log(p + 1e-12)
    newlogp = logp_all[np.arange(m), act]
    entropy = -(p * logp_all).sum(1)
    ratio = np.exp(newlogp - old_logp)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    pg1, pg2 = -adv * ratio, -adv * np.clip(ratio, 1 - clip, 1 + clip)
    inside = (ratio > 1 - clip) & (ratio < 1 + clip)
    dratio = np.where(pg1 >= pg2, -adv, -adv * inside) / m
    onehot = np.zeros_like(logits)
    onehot[np.arange(m), act] = 1.0
    dlogits = ((dratio * ratio)[:, None] * (onehot - p) + (-ent_coef / m) * (-p * (logp_all + entropy[:, None]))).astype(np.float32)
    dv = ((vf_coef / m) * (v - ret))[:, None].astype(np.float32)
    grads = {}
    backward(w, "pi", ac, dlogits, grads)
    backward(w, "v", vc, dv, grads)
    loss = np.maximum(pg1, pg2).mean() - ent_coef * entropy.mean() + vf_coef * 0.5 * ((v - ret) ** 2).mean()
    return loss, grads


def adam_step(w, grads, opt, lr, max_norm=0.5, b1=0.9, b2=0.999, eps=1e-5):
    norm = math.sqrt(sum(float((g * g).sum()) for g in grads.values()))
    scale = min(max_norm / (norm + 1e-6), 1.0)
    opt["n"] += 1
    for k, g in grads.items():
        g = g * scale
        opt["m"][k] = b1 * opt["m"][k] + (1 - b1) * g
        opt["v"][k] = b2 * opt["v"][k] + (1 - b2) * g * g
        mh = opt["m"][k] / (1 - b1 ** opt["n"])
        vh = opt["v"][k] / (1 - b2 ** opt["n"])
        w[k] = (w[k] - lr * mh / (np.sqrt(vh) + eps)).astype(np.float32)


def train_iteration(w, opt, env, it, a):
    n, T = a.n_env, a.t_len
    obs_b = np.zeros((T, n, OBS_DIM), np.float32)
    act_b = np.zeros((T, n), np.int64)
    logp_b = np.zeros((T, n), np.float32)
    val_b = np.zeros((T + 1, n), np.float32)
    rew_b = np.zeros((T, n), np.float32)
    done_b = np.zeros((T, n), np.float32)
    finished = []
    for t in range(T):
        obs = env["state"].astype(np.float32)
        logits, _ = forward(w, "pi", obs)
        value, _ = forward(w, "v", obs)
        probs = softmax(logits)
        action = sample_actions(probs)
        state = physics_step(env["state"], action)
        env["t"] = env["t"] + 1
        done = check_done(state, env["t"])
        env["ep_ret"] += 1.0
        finished += [float(r) for r in env["ep_ret"][done]]
        env["ep_ret"][done] = 0.0
        env["state"], env["t"] = reset_envs(state, env["t"], done)
        obs_b[t], act_b[t], logp_b[t], val_b[t] = obs, action, np.log(probs[np.arange(n), action] + 1e-12), value[:, 0]
        rew_b[t], done_b[t] = 1.0, done
    val_b[T] = forward(w, "v", env["state"].astype(np.float32))[0][:, 0]
    adv, ret = discounted_advantages(rew_b, done_b, val_b, 0.99, 0.95)
    lr = a.lr * (1.0 - (it - 1.0) / a.iters)
    B = n * T
    obs_f, act_f, logp_f, adv_f, ret_f = obs_b.reshape(B, OBS_DIM), act_b.reshape(B), logp_b.reshape(B), adv.reshape(B), ret.reshape(B)
    idx = list(range(B))
    mb = B // 4
    loss = 0.0
    for _ in range(4):
        random.shuffle(idx)
        start = random.randint(0, mb - 1)  # rotate the minibatch boundaries
        order = np.array(idx[start:] + idx[:start])
        for s in range(0, B, mb):
            i = order[s:s + mb]
            loss, grads = ppo_grads(w, obs_f[i], act_f[i], logp_f[i], adv_f[i], ret_f[i], 0.2, 0.01, 0.5)
            adam_step(w, grads, opt, lr)
    return finished, float(loss), lr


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
    np.random.seed(a.seed)
    random.seed(a.seed)
    w = init_weights(a.hidden)
    opt = dict(n=0, m={k: np.zeros_like(x) for k, x in w.items()}, v={k: np.zeros_like(x) for k, x in w.items()})
    state, t = reset_envs(np.zeros((a.n_env, OBS_DIM)), np.zeros(a.n_env, np.int64), np.ones(a.n_env, bool))
    env = dict(state=state, t=t, ep_ret=np.zeros(a.n_env, np.float32))
    log = None
    if a.log_csv:
        f = open(a.log_csv, "w", newline="")
        log = csv.writer(f)
        log.writerow(["iter", "global_step", "episodic_return", "episodes", "loss", "lr", "sps"])
    t0 = time.perf_counter()
    for it in range(1, a.iters + 1):
        finished, loss, lr = train_iteration(w, opt, env, it, a)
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
