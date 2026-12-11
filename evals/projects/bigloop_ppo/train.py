#!/usr/bin/env python3
"""CartPole-v1 + PPO in numpy, written as one big function: the whole training loop (rollout, resets, GAE,
minibatch loop, gradient clipping, Adam) sits inline in main(). Only the physics step and the MLP
forward/backward are small helper functions. Random draws: one np.random.default_rng(seed).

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


def cartpole_step(state, action):
    x, x_dot, theta, theta_dot = state[:, 0], state[:, 1], state[:, 2], state[:, 3]
    force = np.where(action == 1, FORCE_MAG, -FORCE_MAG)
    costheta, sintheta = np.cos(theta), np.sin(theta)
    temp = (force + POLEMASS_LENGTH * theta_dot ** 2 * sintheta) / TOTAL_MASS
    thetaacc = (GRAVITY * sintheta - costheta * temp) / (LENGTH * (4.0 / 3.0 - MASSPOLE * costheta ** 2 / TOTAL_MASS))
    xacc = temp - POLEMASS_LENGTH * thetaacc * costheta / TOTAL_MASS
    return np.stack([x + TAU * x_dot, x_dot + TAU * xacc, theta + TAU * theta_dot, theta_dot + TAU * thetaacc], axis=1)


def mlp_forward(w1, b1, w2, b2, w3, b3, x):
    h1 = np.tanh(x @ w1 + b1)
    h2 = np.tanh(h1 @ w2 + b2)
    return h2 @ w3 + b3, h1, h2


def mlp_backward(w2, w3, x, h1, h2, dout):
    dz2 = (dout @ w3.T) * (1 - h2 * h2)
    dz1 = (dz2 @ w2.T) * (1 - h1 * h1)
    return x.T @ dz1, dz1.sum(0), h1.T @ dz2, dz2.sum(0), h2.T @ dout, dout.sum(0)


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
    n, T, H = a.n_env, a.t_len, a.hidden
    gamma, lam, clip, ent_coef, vf_coef, epochs, n_mb = 0.99, 0.95, 0.2, 0.01, 0.5, 4, 4
    rng = np.random.default_rng(a.seed)

    params = []
    for n_out in (2, 1):  # actor, critic
        for i, o in ((4, H), (H, H), (H, n_out)):
            bound = 1.0 / math.sqrt(i)
            params.append(rng.uniform(-bound, bound, size=(i, o)).astype(np.float32))
            params.append(rng.uniform(-bound, bound, size=o).astype(np.float32))
    m_ = [np.zeros_like(p) for p in params]
    v_ = [np.zeros_like(p) for p in params]
    opt_n = 0
    state = rng.uniform(-0.05, 0.05, size=(n, 4))
    ep_t = np.zeros(n, np.int64)
    ep_ret = np.zeros(n, np.float32)

    log = None
    if a.log_csv:
        f = open(a.log_csv, "w", newline="")
        log = csv.writer(f)
        log.writerow(["iter", "global_step", "episodic_return", "episodes", "loss", "lr", "sps"])
    t0 = time.perf_counter()
    for it in range(1, a.iters + 1):
        lr = a.lr * (1.0 - (it - 1.0) / a.iters)
        obs_b = np.zeros((T, n, 4), np.float32)
        act_b = np.zeros((T, n), np.int64)
        logp_b = np.zeros((T, n), np.float32)
        val_b = np.zeros((T + 1, n), np.float32)
        done_b = np.zeros((T, n), np.float32)
        finished = []
        for t in range(T):
            obs = state.astype(np.float32)
            logits, _, _ = mlp_forward(*params[:6], obs)
            value, _, _ = mlp_forward(*params[6:], obs)
            z = logits - logits.max(1, keepdims=True)
            logp_all = z - np.log(np.exp(z).sum(1, keepdims=True))
            u = rng.random(n)
            action = np.minimum((u[:, None] >= np.cumsum(np.exp(logp_all), 1)).sum(1), 1)
            state = cartpole_step(state, action)
            ep_t += 1
            ep_ret += 1.0
            done = (np.abs(state[:, 0]) > X_LIMIT) | (np.abs(state[:, 2]) > THETA_LIMIT) | (ep_t >= MAX_STEPS)
            finished += [float(r) for r in ep_ret[done]]
            k = int(done.sum())
            if k:
                state[done] = rng.uniform(-0.05, 0.05, size=(k, 4))
                ep_t[done] = 0
                ep_ret[done] = 0.0
            obs_b[t], act_b[t], logp_b[t], val_b[t], done_b[t] = obs, action, logp_all[np.arange(n), action], value[:, 0], done
        val_b[T] = mlp_forward(*params[6:], state.astype(np.float32))[0][:, 0]
        adv = np.zeros((T, n), np.float32)
        last = np.zeros(n, np.float32)
        for t in reversed(range(T)):
            nonterminal = 1.0 - done_b[t]
            delta = 1.0 + gamma * val_b[t + 1] * nonterminal - val_b[t]
            last = delta + gamma * lam * nonterminal * last
            adv[t] = last
        ret = adv + val_b[:T]
        B = n * T
        mb = B // n_mb
        b_obs, b_act, b_logp, b_adv, b_ret = obs_b.reshape(B, 4), act_b.reshape(B), logp_b.reshape(B), adv.reshape(B), ret.reshape(B)
        loss = 0.0
        for _ in range(epochs):
            perm = rng.permutation(B)
            for s in range(0, B, mb):
                i = perm[s:s + mb]
                x = b_obs[i]
                logits, ah1, ah2 = mlp_forward(*params[:6], x)
                v, ch1, ch2 = mlp_forward(*params[6:], x)
                v = v[:, 0]
                z = logits - logits.max(1, keepdims=True)
                logp_all = z - np.log(np.exp(z).sum(1, keepdims=True))
                probs = np.exp(logp_all)
                newlogp = logp_all[np.arange(mb), b_act[i]]
                entropy = -(probs * logp_all).sum(1)
                ratio = np.exp(newlogp - b_logp[i])
                mb_adv = (b_adv[i] - b_adv[i].mean()) / (b_adv[i].std() + 1e-8)
                pg1, pg2 = -mb_adv * ratio, -mb_adv * np.clip(ratio, 1 - clip, 1 + clip)
                loss = np.maximum(pg1, pg2).mean() - ent_coef * entropy.mean() + vf_coef * 0.5 * ((v - b_ret[i]) ** 2).mean()
                inside = (ratio > 1 - clip) & (ratio < 1 + clip)
                dratio = np.where(pg1 >= pg2, -mb_adv, -mb_adv * inside) / mb
                onehot = np.zeros_like(logits)
                onehot[np.arange(mb), b_act[i]] = 1.0
                dlogits = ((dratio * ratio)[:, None] * (onehot - probs) + (-ent_coef / mb) * (-probs * (logp_all + entropy[:, None]))).astype(np.float32)
                dv = ((vf_coef / mb) * (v - b_ret[i]))[:, None].astype(np.float32)
                grads = list(mlp_backward(params[2], params[4], x, ah1, ah2, dlogits)) + list(mlp_backward(params[8], params[10], x, ch1, ch2, dv))
                norm = math.sqrt(sum(float((g * g).sum()) for g in grads))
                scale = min(0.5 / (norm + 1e-6), 1.0)
                opt_n += 1
                for j in range(len(params)):
                    g = grads[j] * np.float32(scale)
                    m_[j] = 0.9 * m_[j] + 0.1 * g
                    v_[j] = 0.999 * v_[j] + 0.001 * g * g
                    params[j] = (params[j] - lr * (m_[j] / (1 - 0.9 ** opt_n)) / (np.sqrt(v_[j] / (1 - 0.999 ** opt_n)) + 1e-5)).astype(np.float32)
        step = it * B
        sps = step / (time.perf_counter() - t0)
        ret_mean = float(np.mean(finished)) if finished else float("nan")
        if log:
            log.writerow([it, step, f"{ret_mean:.4f}", len(finished), f"{loss:.6g}", f"{lr:.6g}", f"{sps:.1f}"])
            f.flush()
        if not a.quiet and (it % 10 == 0 or it == 1):
            print(f"iter={it} global_step={step} episodic_return={ret_mean:.2f} loss={loss:.4f} sps={sps:.0f}", flush=True)
    if log:
        f.close()


if __name__ == "__main__":
    main()
