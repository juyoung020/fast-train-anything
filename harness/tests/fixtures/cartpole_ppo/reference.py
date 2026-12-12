#!/usr/bin/env python3
"""CartPole-v1 + PPO in plain numpy: the reference program of the native-rebuild test fixture.

Written the way a user would write it (no tfa annotations): CartPole dynamics as in gym
(Euler, 0.02 s, termination at |x| > 2.4 or |theta| > 12 deg, truncation at 500 steps),
PPO as in CleanRL ppo.py (separate actor/critic tanh MLPs, GAE, clipped policy and value loss,
entropy bonus, per-minibatch advantage normalization, global grad-norm clip, Adam with
linear LR annealing). Every random draw comes from one np.random.Generator(seed) in a fixed order:
init_weights -> reset (all envs) -> per iteration: [action_sample, reset]*t_len, minibatch_perm*epochs.

Usage: python reference.py --seed 0 --n-env 8 --iters 1000 [--log-csv run.csv]
"""
import argparse
import csv
import math
import sys
import time

import numpy as np

# CartPole-v1 (gym classic_control)
GRAVITY = 9.8
MASSCART = 1.0
MASSPOLE = 0.1
TOTAL_MASS = MASSCART + MASSPOLE
LENGTH = 0.5  # half the pole length
POLEMASS_LENGTH = MASSPOLE * LENGTH
FORCE_MAG = 10.0
TAU = 0.02
THETA_LIMIT = 12 * 2 * math.pi / 360
X_LIMIT = 2.4
MAX_STEPS = 500
OBS_DIM = 4
N_ACT = 2


# ----------------------------------------------------------------------------- environment

def physics_step(state, action):
    """One Euler step for every env. state [n,4] f64 (x, x_dot, theta, theta_dot), action [n] int."""
    x, x_dot, theta, theta_dot = state[:, 0], state[:, 1], state[:, 2], state[:, 3]
    force = np.where(action == 1, FORCE_MAG, -FORCE_MAG)
    costheta = np.cos(theta)
    sintheta = np.sin(theta)
    temp = (force + POLEMASS_LENGTH * theta_dot * theta_dot * sintheta) / TOTAL_MASS
    thetaacc = (GRAVITY * sintheta - costheta * temp) / (LENGTH * (4.0 / 3.0 - MASSPOLE * costheta * costheta / TOTAL_MASS))
    xacc = temp - POLEMASS_LENGTH * thetaacc * costheta / TOTAL_MASS
    return np.stack([x + TAU * x_dot, x_dot + TAU * xacc, theta + TAU * theta_dot, theta_dot + TAU * thetaacc], axis=1)


def terminal(state, t):
    """(terminated, truncated) after a step; t = steps taken in the current episode."""
    terminated = (np.abs(state[:, 0]) > X_LIMIT) | (np.abs(state[:, 2]) > THETA_LIMIT)
    truncated = t >= MAX_STEPS
    return terminated, truncated


def reset_done(state, t, done, rng):
    """Auto-reset: envs with done get a fresh state ~ U(-0.05, 0.05)^4 (drawn in env order) and t = 0."""
    n = int(done.sum())
    if n:
        state = state.copy()
        state[done] = rng.uniform(-0.05, 0.05, size=(n, OBS_DIM))
    return state, np.where(done, 0, t)


def observe(state):
    return state.astype(np.float32)


# ----------------------------------------------------------------------------- networks
# params: one flat f32 vector. Packing order (row-major, x @ W + b):
#   actor  W1[obs,h] b1[h] W2[h,h] b2[h] W3[h,n_act] b3[n_act]
#   critic W1[obs,h] b1[h] W2[h,h] b2[h] W3[h,1]     b3[1]

def layer_shapes(hidden):
    shapes = []
    for out in (N_ACT, 1):
        shapes += [(OBS_DIM, hidden), (hidden,), (hidden, hidden), (hidden,), (hidden, out), (out,)]
    return shapes


def unpack(params, hidden):
    views, off = [], 0
    for s in layer_shapes(hidden):
        n = int(np.prod(s))
        views.append(params[off:off + n].reshape(s))
        off += n
    return views


def init_params(hidden, rng):
    """PyTorch nn.Linear default: W and b ~ U(-1/sqrt(fan_in), 1/sqrt(fan_in)), one draw per tensor."""
    parts = []
    for s in layer_shapes(hidden):
        fan_in = s[0] if len(s) == 2 else parts[-1].shape[0]
        bound = 1.0 / math.sqrt(fan_in)
        parts.append(rng.uniform(-bound, bound, size=s).astype(np.float32))
    return np.concatenate([p.ravel() for p in parts])


def mlp(x, w1, b1, w2, b2, w3, b3):
    h1 = np.tanh(x @ w1 + b1)
    h2 = np.tanh(h1 @ w2 + b2)
    return h1, h2, h2 @ w3 + b3


def log_softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def policy_forward(params, obs, hidden):
    """Rollout forward: logits [n, n_act] and value [n]."""
    p = unpack(params, hidden)
    _, _, logits = mlp(obs, *p[:6])
    _, _, v = mlp(obs, *p[6:])
    return logits, v[:, 0]


def sample_action(logits, rng):
    """Inverse-CDF categorical sample with one uniform per env; returns (action, log_prob)."""
    logp_all = log_softmax(logits)
    cdf = np.cumsum(np.exp(logp_all), axis=1)
    u = rng.random(logits.shape[0])
    action = np.minimum((u[:, None] >= cdf).sum(axis=1), logits.shape[1] - 1)
    return action, logp_all[np.arange(len(action)), action]


# ----------------------------------------------------------------------------- PPO

def gae(rewards, dones, values, gamma, lam):
    """rewards, dones [T, n]; values [T+1, n] (last row = value of the obs after the rollout)."""
    t_len = rewards.shape[0]
    adv = np.zeros_like(rewards)
    last = np.zeros(rewards.shape[1], dtype=rewards.dtype)
    for t in reversed(range(t_len)):
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * values[t + 1] * nonterminal - values[t]
        last = delta + gamma * lam * nonterminal * last
        adv[t] = last
    return adv, adv + values[:t_len]


def mlp_forward_train(params, obs, hidden):
    """Minibatch forward of both nets, keeping the activations for the backward pass."""
    p = unpack(params, hidden)
    ah1, ah2, logits = mlp(obs, *p[:6])
    ch1, ch2, v = mlp(obs, *p[6:])
    return logits, v[:, 0], ah1, ah2, ch1, ch2


def ppo_loss(logits, v, act, old_logp, adv, ret, old_val, hp):
    """Clipped PPO loss for one minibatch: (stats[loss, pg, v, entropy, approx_kl], dloss/dlogits, dloss/dvalue).
    Ties in max() take the first branch."""
    m = logits.shape[0]
    logp_all = log_softmax(logits)
    probs = np.exp(logp_all)
    idx = np.arange(m)
    newlogp = logp_all[idx, act]
    entropy = -(probs * logp_all).sum(axis=1)
    ratio = np.exp(newlogp - old_logp)
    if hp["norm_adv"]:
        adv = (adv - adv.mean()) / (adv.std(ddof=1) + 1e-8)
    c = hp["clip_coef"]
    pg1 = -adv * ratio
    pg2 = -adv * np.clip(ratio, 1 - c, 1 + c)
    pg_loss = np.maximum(pg1, pg2).mean()
    if hp["clip_vloss"]:
        v_unclipped = (v - ret) ** 2
        v_clip = old_val + np.clip(v - old_val, -c, c)
        v_clipped = (v_clip - ret) ** 2
        v_loss = 0.5 * np.maximum(v_unclipped, v_clipped).mean()
    else:
        v_loss = 0.5 * ((v - ret) ** 2).mean()
    ent = entropy.mean()
    loss = pg_loss - hp["ent_coef"] * ent + hp["vf_coef"] * v_loss

    inside = (ratio > 1 - c) & (ratio < 1 + c)
    dratio = np.where(pg1 >= pg2, -adv, -adv * inside) / m
    dnewlogp = dratio * ratio
    onehot = np.zeros_like(logits)
    onehot[idx, act] = 1.0
    dlogits = dnewlogp[:, None] * (onehot - probs)
    dlogits += (-hp["ent_coef"] / m) * (-probs * (logp_all + entropy[:, None]))
    if hp["clip_vloss"]:
        dv = np.where(v_unclipped >= v_clipped, 2 * (v - ret), 2 * (v_clip - ret) * (np.abs(v - old_val) < c))
    else:
        dv = 2 * (v - ret)
    dv = (hp["vf_coef"] * 0.5 / m) * dv
    approx_kl = ((ratio - 1) - np.log(ratio)).mean()
    stats = np.array([loss, pg_loss, v_loss, ent, approx_kl], dtype=np.float32)
    return stats, dlogits.astype(logits.dtype), dv.astype(logits.dtype)


def mlp_backward(params, obs, ah1, ah2, ch1, ch2, dlogits, dv, hidden):
    """d(loss)/d(params) from the output gradients (same packing as params)."""
    aw1, ab1, aw2, ab2, aw3, ab3, cw1, cb1, cw2, cb2, cw3, cb3 = unpack(params, hidden)

    def back(x, h1, h2, w2, w3, dout):
        dw3 = h2.T @ dout
        db3 = dout.sum(axis=0)
        dz2 = (dout @ w3.T) * (1 - h2 * h2)
        dw2 = h1.T @ dz2
        db2 = dz2.sum(axis=0)
        dz1 = (dz2 @ w2.T) * (1 - h1 * h1)
        return [x.T @ dz1, dz1.sum(axis=0), dw2, db2, dw3, db3]

    grads = back(obs, ah1, ah2, aw2, aw3, dlogits) + back(obs, ch1, ch2, cw2, cw3, dv[:, None])
    return np.concatenate([g.ravel() for g in grads]).astype(params.dtype)


def clip_grad_norm(grad, max_norm):
    """torch.nn.utils.clip_grad_norm_: g *= min(max_norm / (||g|| + 1e-6), 1)."""
    norm = np.sqrt((grad.astype(np.float32) ** 2).sum(dtype=np.float32))
    return grad * np.float32(min(max_norm / (norm + 1e-6), 1.0))


def adamw_update(params, grad, m, v, step, lr, hp):
    """torch.optim.AdamW update (decoupled weight decay; step counts from 1)."""
    b1, b2, eps, wd = hp["adam_b1"], hp["adam_b2"], hp["adam_eps"], hp["weight_decay"]
    params = params * np.float32(1 - lr * wd)
    m = b1 * m + (1 - b1) * grad
    v = b2 * v + (1 - b2) * grad * grad
    bc1 = 1 - b1 ** step
    bc2 = 1 - b2 ** step
    denom = np.sqrt(v) / np.float32(math.sqrt(bc2)) + np.float32(eps)
    params = params - np.float32(lr / bc1) * m / denom
    return params.astype(np.float32), m.astype(np.float32), v.astype(np.float32)


# ----------------------------------------------------------------------------- training loop

def train_iteration(st, it, hp, rng):
    """One PPO iteration: t_len vectorized env steps, GAE, epochs x minibatches of updates."""
    n, t_len, h = hp["n_env"], hp["t_len"], hp["hidden"]
    obs_buf = np.zeros((t_len, n, OBS_DIM), np.float32)
    act_buf = np.zeros((t_len, n), np.int64)
    logp_buf = np.zeros((t_len, n), np.float32)
    val_buf = np.zeros((t_len + 1, n), np.float32)
    rew_buf = np.zeros((t_len, n), np.float32)
    done_buf = np.zeros((t_len, n), np.float32)
    finished = []
    for t in range(t_len):
        obs = observe(st["state"])
        logits, value = policy_forward(st["params"], obs, h)
        action, logp = sample_action(logits, rng)
        state = physics_step(st["state"], action)
        ep_t = st["t"] + 1
        terminated, truncated = terminal(state, ep_t)
        done = terminated | truncated
        reward = np.ones(n, np.float32)
        st["ep_ret"] = st["ep_ret"] + reward
        for e in np.flatnonzero(done):
            finished.append((float(st["ep_ret"][e]), int(ep_t[e])))
        st["ep_ret"] = np.where(done, 0.0, st["ep_ret"]).astype(np.float32)
        st["state"], st["t"] = reset_done(state, ep_t, done, rng)
        obs_buf[t], act_buf[t], logp_buf[t], val_buf[t] = obs, action, logp, value
        rew_buf[t], done_buf[t] = reward, done
    _, val_buf[t_len] = policy_forward(st["params"], observe(st["state"]), h)
    adv, ret = gae(rew_buf, done_buf, val_buf, hp["gamma"], hp["lam"])

    lr = hp["lr"] * (1.0 - (it - 1.0) / hp["iters"]) if hp["anneal_lr"] else hp["lr"]
    batch = n * t_len
    mb = batch // hp["n_mb"]
    b_obs, b_act, b_logp = obs_buf.reshape(batch, OBS_DIM), act_buf.reshape(batch), logp_buf.reshape(batch)
    b_adv, b_ret, b_val = adv.reshape(batch), ret.reshape(batch), val_buf[:t_len].reshape(batch)
    stats = None
    for _ in range(hp["epochs"]):
        perm = rng.permutation(batch)
        for s in range(0, batch, mb):
            i = perm[s:s + mb]
            logits, v, ah1, ah2, ch1, ch2 = mlp_forward_train(st["params"], b_obs[i], h)
            stats, dlogits, dv = ppo_loss(logits, v, b_act[i], b_logp[i], b_adv[i], b_ret[i], b_val[i], hp)
            grad = mlp_backward(st["params"], b_obs[i], ah1, ah2, ch1, ch2, dlogits, dv, h)
            grad = clip_grad_norm(grad, hp["max_grad_norm"])
            st["opt_step"] += 1
            st["params"], st["adam_m"], st["adam_v"] = adamw_update(st["params"], grad, st["adam_m"], st["adam_v"], st["opt_step"], lr, hp)
    return st, finished, stats, lr


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-env", type=int, default=8)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--t-len", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--log-csv", default=None, help="per-iteration metrics CSV")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    hp = dict(seed=a.seed, n_env=a.n_env, t_len=a.t_len, iters=a.iters, hidden=a.hidden, epochs=a.epochs, n_mb=a.minibatches,
              lr=a.lr, anneal_lr=True, gamma=0.99, lam=0.95, clip_coef=0.2, clip_vloss=True, ent_coef=0.01, vf_coef=0.5,
              max_grad_norm=0.5, adam_b1=0.9, adam_b2=0.999, adam_eps=1e-5, weight_decay=0.0, norm_adv=True)
    if (a.n_env * a.t_len) % a.minibatches:
        sys.exit("n_env * t_len must be divisible by --minibatches")

    rng = np.random.default_rng(a.seed)
    params = init_params(a.hidden, rng)
    state, t = reset_done(np.zeros((a.n_env, OBS_DIM)), np.zeros(a.n_env, np.int64), np.ones(a.n_env, bool), rng)
    st = dict(state=state, t=t, params=params, adam_m=np.zeros_like(params), adam_v=np.zeros_like(params), opt_step=0,
              ep_ret=np.zeros(a.n_env, np.float32))

    log = None
    if a.log_csv:
        f = open(a.log_csv, "w", newline="")
        log = csv.writer(f)
        log.writerow(["iter", "global_step", "episodic_return", "episodic_length", "episodes", "loss", "pg_loss", "v_loss", "entropy", "approx_kl", "lr", "sps"])
    t0 = time.perf_counter()
    for it in range(1, a.iters + 1):
        st, finished, stats, lr = train_iteration(st, it, hp, rng)
        step = it * a.n_env * a.t_len
        sps = step / (time.perf_counter() - t0)
        ret = np.mean([r for r, _ in finished]) if finished else float("nan")
        length = np.mean([l for _, l in finished]) if finished else float("nan")
        if log:
            log.writerow([it, step, f"{ret:.4f}", f"{length:.2f}", len(finished)] + [f"{x:.6g}" for x in stats] + [f"{lr:.6g}", f"{sps:.1f}"])
            f.flush()
        if not a.quiet and (it % 10 == 0 or it == 1):
            print(f"iter={it} global_step={step} episodic_return={ret:.2f} loss={stats[0]:.4f} sps={sps:.0f}", flush=True)
    if log:
        f.close()


if __name__ == "__main__":
    main()
