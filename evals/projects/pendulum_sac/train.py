#!/usr/bin/env python3
"""Pendulum-v1 + SAC in plain numpy: continuous action, off-policy, replay buffer.

Pendulum dynamics as in gym classic_control Pendulum-v1 (g = 10, m = 1, l = 1, dt = 0.05,
torque clipped to +-2, speed clipped to +-8, reward -(theta^2 + 0.1 theta_dot^2 + 0.001 u^2),
truncation at 200 steps, reset theta ~ U(-pi, pi), theta_dot ~ U(-1, 1)).

SAC as in CleanRL sac_continuous_action.py: tanh-squashed Gaussian actor (log-std squashed into
[-5, 2]), twin Q critics with Polyak-averaged targets, automatic entropy tuning (target entropy
= -act_dim), uniform random actions before learning starts, one gradient step per env step,
Adam for actor, critics and log_alpha. Truncation is not a terminal (targets bootstrap).
Every random draw comes from one np.random.Generator(seed) in a fixed order:
init_params (actor, q1, q2) -> reset (all envs) -> per env step: [random_action | actor_noise],
reset, then (after learning_starts) replay_indices, target_noise, actor_noise.

Usage: python train.py --seed 0 --total-steps 15000 [--log-csv run.csv]
"""
import argparse
import csv
import math
import time

import numpy as np

# Pendulum-v1
G = 10.0
M = 1.0
L = 1.0
DT = 0.05
MAX_SPEED = 8.0
MAX_TORQUE = 2.0
MAX_STEPS = 200
OBS_DIM = 3
ACT_DIM = 1
LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0
LOG_2PI = math.log(2 * math.pi)


# ----------------------------------------------------------------------------- environment

def physics_step(state, torque):
    """state [n,2] f64 (theta, theta_dot), torque [n,1] -> (next state, reward f32 [n])."""
    th, thdot = state[:, 0], state[:, 1]
    u = np.clip(torque[:, 0].astype(np.float64), -MAX_TORQUE, MAX_TORQUE)
    ang = ((th + math.pi) % (2 * math.pi)) - math.pi
    cost = ang ** 2 + 0.1 * thdot ** 2 + 0.001 * u ** 2
    newthdot = np.clip(thdot + (3 * G / (2 * L) * np.sin(th) + 3.0 / (M * L * L) * u) * DT, -MAX_SPEED, MAX_SPEED)
    newth = th + newthdot * DT
    return np.stack([newth, newthdot], axis=1), (-cost).astype(np.float32)


def reset_done(state, t, done, rng):
    """Auto-reset done envs: one uniform [n,2] draw scaled to theta in [-pi, pi), theta_dot in [-1, 1)."""
    n = int(done.sum())
    if n:
        state = state.copy()
        state[done] = rng.uniform(-1.0, 1.0, size=(n, 2)) * np.array([math.pi, 1.0])
    return state, np.where(done, 0, t)


def observe(state):
    return np.stack([np.cos(state[:, 0]), np.sin(state[:, 0]), state[:, 1]], axis=1).astype(np.float32)


# ----------------------------------------------------------------------------- networks
# Each network is one flat f32 vector, packing W1[in,h] b1[h] W2[h,h] b2[h] W3[h,out] b3[out] (x @ W + b).
#   actor : in = obs, out = 2*act (mean, raw log_std)
#   q1, q2: in = obs + act, out = 1

def net_shapes(n_in, hidden, n_out):
    return [(n_in, hidden), (hidden,), (hidden, hidden), (hidden,), (hidden, n_out), (n_out,)]


def unpack(params, shapes):
    views, off = [], 0
    for s in shapes:
        k = int(np.prod(s))
        views.append(params[off:off + k].reshape(s))
        off += k
    return views


def init_net(shapes, rng):
    """nn.Linear default init: U(+-1/sqrt(fan_in)) per tensor, one draw each."""
    parts = []
    for s in shapes:
        fan_in = s[0] if len(s) == 2 else parts[-1].shape[0]
        bound = 1.0 / math.sqrt(fan_in)
        parts.append(rng.uniform(-bound, bound, size=s).astype(np.float32))
    return np.concatenate([p.ravel() for p in parts])


def mlp_forward(params, x, shapes):
    """ReLU MLP. Returns (out, cache) with the activations needed by mlp_backward."""
    w1, b1, w2, b2, w3, b3 = unpack(params, shapes)
    h1 = np.maximum(x @ w1 + b1, 0)
    h2 = np.maximum(h1 @ w2 + b2, 0)
    return h2 @ w3 + b3, (x, h1, h2)


def mlp_backward(params, cache, dout, shapes):
    """(d params flat, d input) from d out."""
    _, _, w2, _, w3, _ = unpack(params, shapes)
    x, h1, h2 = cache
    dw3 = h2.T @ dout
    db3 = dout.sum(axis=0)
    dz2 = (dout @ w3.T) * (h2 > 0)
    dw2 = h1.T @ dz2
    db2 = dz2.sum(axis=0)
    dz1 = (dz2 @ w2.T) * (h1 > 0)
    w1 = unpack(params, shapes)[0]
    dx = dz1 @ w1.T
    grads = [x.T @ dz1, dz1.sum(axis=0), dw2, db2, dw3, db3]
    return np.concatenate([g.ravel() for g in grads]).astype(np.float32), dx


# ----------------------------------------------------------------------------- SAC pieces

def actor_sample(actor, obs, shapes, rng):
    """Reparameterized tanh-Gaussian sample. Returns (action [n,act], logp [n], cache for actor_backward)."""
    out, mcache = mlp_forward(actor, obs, shapes)
    mean, raw = out[:, :ACT_DIM], out[:, ACT_DIM:]
    tr = np.tanh(raw)
    log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (tr + 1)
    std = np.exp(log_std)
    eps = rng.standard_normal(mean.shape).astype(np.float32)
    x = mean + std * eps
    y = np.tanh(x)
    squash = MAX_TORQUE * (1 - y * y) + 1e-6
    logp = (-0.5 * eps * eps - log_std - 0.5 * LOG_2PI - np.log(squash)).sum(axis=1)
    return (y * MAX_TORQUE).astype(np.float32), logp.astype(np.float32), (mcache, tr, std, eps, y, squash)


def actor_backward(actor, cache, dlogp, daction, shapes):
    """d actor params from d logp [n] and d action [n,act] (reparameterized: eps fixed)."""
    mcache, tr, std, eps, y, squash = cache
    dlogp = dlogp[:, None]
    dx = daction * MAX_TORQUE * (1 - y * y) + dlogp * (MAX_TORQUE * 2 * y * (1 - y * y) / squash)
    dmean = dx
    dlog_std = dx * std * eps - dlogp
    draw = dlog_std * 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (1 - tr * tr)
    g, _ = mlp_backward(actor, mcache, np.concatenate([dmean, draw], axis=1).astype(np.float32), shapes)
    return g


def critic_update(st, b, hp, rng):
    """Twin-Q TD update on batch b. Returns (q1 loss, q2 loss, mean q1)."""
    na, ql, qs = st["shapes"]
    next_a, next_logp, _ = actor_sample(st["actor"], b["next_obs"], na, rng)
    sa_next = np.concatenate([b["next_obs"], next_a], axis=1)
    q1t, _ = mlp_forward(st["q1_t"], sa_next, qs)
    q2t, _ = mlp_forward(st["q2_t"], sa_next, qs)
    alpha = np.float32(math.exp(st["log_alpha"]))
    target = b["rew"] + hp["gamma"] * (1.0 - b["term"]) * (np.minimum(q1t, q2t)[:, 0] - alpha * next_logp)
    sa = np.concatenate([b["obs"], b["act"]], axis=1)
    m = sa.shape[0]
    out = []
    for k in ("q1", "q2"):
        q, cache = mlp_forward(st[k], sa, qs)
        err = q[:, 0] - target
        g, _ = mlp_backward(st[k], cache, (2.0 / m * err)[:, None].astype(np.float32), qs)
        st[k], st[k + "_m"], st[k + "_v"] = adam_update(st[k], g, st[k + "_m"], st[k + "_v"], st["opt_step"], hp["q_lr"], hp)
        out.append(float((err * err).mean()))
        if k == "q1":
            q1_mean = float(q.mean())
    return out[0], out[1], q1_mean


def actor_alpha_update(st, b, hp, rng):
    """Actor loss mean(alpha * logp - min Q) and alpha loss -mean(alpha * (logp + target_entropy)). Returns (actor loss, alpha loss)."""
    na, ql, qs = st["shapes"]
    alpha = np.float32(math.exp(st["log_alpha"]))
    a, logp, acache = actor_sample(st["actor"], b["obs"], na, rng)
    sa = np.concatenate([b["obs"], a], axis=1)
    q1, c1 = mlp_forward(st["q1"], sa, qs)
    q2, c2 = mlp_forward(st["q2"], sa, qs)
    m = sa.shape[0]
    use1 = (q1 <= q2).astype(np.float32)              # ties -> q1
    dq = np.float32(-1.0 / m)
    _, dsa1 = mlp_backward(st["q1"], c1, dq * use1, qs)
    _, dsa2 = mlp_backward(st["q2"], c2, dq * (1 - use1), qs)
    daction = (dsa1 + dsa2)[:, OBS_DIM:]
    dlogp = np.full(m, alpha / m, np.float32)
    g = actor_backward(st["actor"], acache, dlogp, daction, na)
    actor_loss = float((alpha * logp - np.minimum(q1, q2)[:, 0]).mean())
    st["actor"], st["actor_m"], st["actor_v"] = adam_update(st["actor"], g, st["actor_m"], st["actor_v"], st["opt_step"], hp["policy_lr"], hp)

    gap = float((logp + hp["target_entropy"]).mean())
    g_alpha = np.array([-math.exp(st["log_alpha"]) * gap], np.float32)
    la, st["alpha_m"], st["alpha_v"] = adam_update(np.array([st["log_alpha"]], np.float32), g_alpha, st["alpha_m"], st["alpha_v"],
                                                   st["opt_step"], hp["q_lr"], hp)
    st["log_alpha"] = float(la[0])
    return actor_loss, -math.exp(st["log_alpha"]) * gap


def soft_update(target, online, tau):
    return ((1 - tau) * target + tau * online).astype(np.float32)


def adam_update(params, grad, m, v, step, lr, hp):
    """torch.optim.Adam update (step counts from 1)."""
    b1, b2, eps = 0.9, 0.999, 1e-8
    m = b1 * m + (1 - b1) * grad
    v = b2 * v + (1 - b2) * grad * grad
    bc1 = 1 - b1 ** step
    bc2 = 1 - b2 ** step
    denom = np.sqrt(v) / np.float32(math.sqrt(bc2)) + np.float32(eps)
    params = params - np.float32(lr / bc1) * m / denom
    return params.astype(np.float32), m.astype(np.float32), v.astype(np.float32)


def sample_batch(buf, size, batch, rng):
    idx = rng.integers(0, size, size=batch)
    return {k: v[idx] for k, v in buf.items()}


# ----------------------------------------------------------------------------- training loop

def env_step(st, hp, rng):
    """One vectorized env step: act, simulate, store transitions, auto-reset. Returns finished episode returns."""
    n = hp["n_env"]
    obs = observe(st["state"])
    if st["global_step"] < hp["learning_starts"]:
        action = rng.uniform(-MAX_TORQUE, MAX_TORQUE, size=(n, ACT_DIM)).astype(np.float32)
    else:
        action, _, _ = actor_sample(st["actor"], obs, st["shapes"][0], rng)
    state, reward = physics_step(st["state"], action)
    ep_t = st["t"] + 1
    truncated = ep_t >= MAX_STEPS
    next_obs = observe(state)                       # real next obs (before reset), as with gym final_observation
    buf, p = st["buf"], st["buf_pos"]
    for e in range(n):
        j = (p + e) % hp["buffer_size"]
        buf["obs"][j], buf["act"][j], buf["rew"][j], buf["next_obs"][j], buf["term"][j] = obs[e], action[e], reward[e], next_obs[e], 0.0
    st["buf_pos"] = (p + n) % hp["buffer_size"]
    st["buf_size"] = min(st["buf_size"] + n, hp["buffer_size"])
    st["ep_ret"] = st["ep_ret"] + reward
    finished = [float(st["ep_ret"][e]) for e in np.flatnonzero(truncated)]
    st["ep_ret"] = np.where(truncated, 0.0, st["ep_ret"]).astype(np.float32)
    st["state"], st["t"] = reset_done(state, ep_t, truncated, rng)
    st["global_step"] += n
    return finished


def train_step(st, hp, rng):
    """One SAC gradient step (critics, actor + alpha, Polyak targets)."""
    b = sample_batch(st["buf"], st["buf_size"], hp["batch_size"], rng)
    st["opt_step"] += 1
    q1l, q2l, q1m = critic_update(st, b, hp, rng)
    al, alpha_l = actor_alpha_update(st, b, hp, rng)
    st["q1_t"] = soft_update(st["q1_t"], st["q1"], hp["tau"])
    st["q2_t"] = soft_update(st["q2_t"], st["q2"], hp["tau"])
    return np.array([q1l, q2l, q1m, al, math.exp(st["log_alpha"]), alpha_l], np.float32)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-env", type=int, default=1)
    ap.add_argument("--total-steps", type=int, default=15000)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--learning-starts", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=200, help="env steps per CSV row")
    ap.add_argument("--log-csv", default=None)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    hp = dict(seed=a.seed, n_env=a.n_env, total_steps=a.total_steps, hidden=a.hidden, batch_size=a.batch_size,
              learning_starts=a.learning_starts, buffer_size=100_000, gamma=0.99, tau=0.005, policy_lr=3e-4, q_lr=1e-3,
              target_entropy=-float(ACT_DIM), alpha_init=1.0)

    rng = np.random.default_rng(a.seed)
    na = net_shapes(OBS_DIM, a.hidden, 2 * ACT_DIM)
    qs = net_shapes(OBS_DIM + ACT_DIM, a.hidden, 1)
    actor = init_net(na, rng)
    q1 = init_net(qs, rng)
    q2 = init_net(qs, rng)
    state, t = reset_done(np.zeros((a.n_env, 2)), np.zeros(a.n_env, np.int64), np.ones(a.n_env, bool), rng)
    bs = hp["buffer_size"]
    st = dict(shapes=(na, None, qs), state=state, t=t, actor=actor, q1=q1, q2=q2, q1_t=q1.copy(), q2_t=q2.copy(),
              log_alpha=math.log(hp["alpha_init"]), opt_step=0, global_step=0, ep_ret=np.zeros(a.n_env, np.float32),
              buf=dict(obs=np.zeros((bs, OBS_DIM), np.float32), act=np.zeros((bs, ACT_DIM), np.float32), rew=np.zeros(bs, np.float32),
                       next_obs=np.zeros((bs, OBS_DIM), np.float32), term=np.zeros(bs, np.float32)),
              buf_pos=0, buf_size=0)
    for k in ("actor", "q1", "q2"):
        st[k + "_m"], st[k + "_v"] = np.zeros_like(st[k]), np.zeros_like(st[k])
    st["alpha_m"], st["alpha_v"] = np.zeros(1, np.float32), np.zeros(1, np.float32)

    log = None
    if a.log_csv:
        f = open(a.log_csv, "w", newline="")
        log = csv.writer(f)
        log.writerow(["global_step", "episodic_return", "episodes", "q1_loss", "q2_loss", "q1_mean", "actor_loss", "alpha", "alpha_loss", "sps"])
    t0 = time.perf_counter()
    finished, stats, next_log = [], np.full(6, np.nan, np.float32), a.log_every
    while st["global_step"] < a.total_steps:
        finished += env_step(st, hp, rng)
        if st["global_step"] >= hp["learning_starts"]:
            stats = train_step(st, hp, rng)
        if st["global_step"] >= next_log:
            next_log += a.log_every
            gs = st["global_step"]
            sps = gs / (time.perf_counter() - t0)
            ret = np.mean(finished) if finished else float("nan")
            if log:
                log.writerow([gs, f"{ret:.4f}", len(finished)] + [f"{x:.6g}" for x in stats] + [f"{sps:.1f}"])
                f.flush()
            if not a.quiet and gs % (5 * a.log_every) == 0:
                print(f"global_step={gs} episodic_return={ret:.2f} q1_loss={stats[0]:.4f} alpha={stats[4]:.4f} sps={sps:.0f}", flush=True)
            finished = []
    if log:
        f.close()


if __name__ == "__main__":
    main()
