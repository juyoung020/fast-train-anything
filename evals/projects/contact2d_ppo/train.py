#!/usr/bin/env python3
"""Push2D + continuous PPO in plain numpy: a small 2D rigid-body task with contact.

Task: a disk "pusher" (actuated by a 2D force) must push a heavier disk "box" onto a goal inside a
walled 2x2 arena. Physics: penalty contacts (spring-damper normal force) between pusher and box and
between each disk and the four walls, Coulomb friction at the pusher-box contact (regularized with
tanh), smooth ground friction on the box, linear damping on the pusher, semi-implicit Euler with
4 substeps per control step (dt = 0.0125 s, control 0.05 s). Episode ends on success
(|box - goal| < 0.1) or truncation at 200 steps.

PPO as in CleanRL ppo_continuous_action.py: separate tanh MLP actor (mean) / critic, state-independent
log-std, GAE, clipped policy loss, unclipped value loss, per-minibatch advantage normalization,
global grad-norm clip, Adam with linear LR annealing. Every random draw comes from one
np.random.Generator(seed) in a fixed order:
init_params -> reset (all envs) -> per iteration: [action_noise, reset]*t_len, minibatch_perm*epochs.

Usage: python train.py --seed 0 --n-env 16 --iters 300 [--log-csv run.csv]
"""
import argparse
import csv
import math
import sys
import time

import numpy as np

# ----------------------------------------------------------------------------- physics constants
ARENA = 1.0            # walls at x, y = +-ARENA
R_PUSHER = 0.08
R_BOX = 0.12
M_PUSHER = 1.0
M_BOX = 2.0
F_MAX = 12.0           # pusher force per action unit
PUSHER_DAMP = 3.0      # linear damping on the pusher [N s/m]
K_CONTACT = 2000.0     # penalty stiffness
C_CONTACT = 20.0       # penalty damping (only while approaching)
MU_CONTACT = 0.4       # pusher-box Coulomb friction
MU_GROUND = 0.3        # box ground friction
G = 9.81
V_SLIP = 0.05          # tanh regularization speed for friction
DT = 0.0125
SUBSTEPS = 4
MAX_STEPS = 200
GOAL_TOL = 0.1
OBS_DIM = 12
ACT_DIM = 2
# state layout [n, 10] f64: pusher p(2) v(2), box q(2) u(2), goal g(2)


# ----------------------------------------------------------------------------- environment

def wall_force(pos, vel, radius):
    """Penalty force from the four walls on disks at pos [n,2] with vel [n,2]."""
    f = np.zeros_like(pos)
    for sign in (1.0, -1.0):
        pen = sign * pos + radius - ARENA                      # >0 when past the wall on that side
        vn = sign * vel                                        # speed into the wall
        fn = np.where(pen > 0, K_CONTACT * pen + C_CONTACT * np.maximum(vn, 0.0), 0.0)
        f -= sign * fn
    return f


def contact_force(p, v, q, u):
    """Pusher-box disk contact: force on the box [n,2] (the pusher gets the opposite) and penetration [n]."""
    d = q - p
    dist = np.sqrt((d * d).sum(axis=1))
    n = d / np.maximum(dist, 1e-9)[:, None]
    pen = R_PUSHER + R_BOX - dist
    rel = u - v                                                # box velocity relative to pusher
    vn = (rel * n).sum(axis=1)
    fn = np.where(pen > 0, np.maximum(K_CONTACT * pen - C_CONTACT * np.minimum(vn, 0.0), 0.0), 0.0)
    t = np.stack([-n[:, 1], n[:, 0]], axis=1)
    vt = (rel * t).sum(axis=1)
    ft = -MU_CONTACT * fn * np.tanh(vt / V_SLIP)
    return fn[:, None] * n + ft[:, None] * t, pen


def physics_step(state, action):
    """One control step (SUBSTEPS semi-implicit Euler substeps) for every env. action [n,2] f32 in any range (clipped)."""
    a = np.clip(action.astype(np.float64), -1.0, 1.0)
    p, v, q, u, g = state[:, 0:2], state[:, 2:4], state[:, 4:6], state[:, 6:8], state[:, 8:10]
    for _ in range(SUBSTEPS):
        fc, _ = contact_force(p, v, q, u)
        speed = np.sqrt((u * u).sum(axis=1, keepdims=True))
        f_ground = -MU_GROUND * M_BOX * G * np.tanh(speed / V_SLIP) * u / np.maximum(speed, 1e-9)
        fp = F_MAX * a - PUSHER_DAMP * v - fc + wall_force(p, v, R_PUSHER)
        fb = fc + f_ground + wall_force(q, u, R_BOX)
        v = v + DT * fp / M_PUSHER
        u = u + DT * fb / M_BOX
        p = p + DT * v
        q = q + DT * u
    return np.concatenate([p, v, q, u, g], axis=1)


def goal_dist(state):
    d = state[:, 4:6] - state[:, 8:10]
    return np.sqrt((d * d).sum(axis=1))


def reward_and_done(prev_state, state, t):
    """Potential-based progress reward, small reach shaping and time cost, success bonus; (reward f32, terminated, truncated)."""
    dist = goal_dist(state)
    progress = goal_dist(prev_state) - dist
    reach = np.sqrt(((state[:, 4:6] - state[:, 0:2]) ** 2).sum(axis=1))
    success = dist < GOAL_TOL
    reward = 10.0 * progress - 0.05 * reach - 0.01 + 5.0 * success
    return reward.astype(np.float32), success, t >= MAX_STEPS


def reset_done(state, t, done, rng):
    """Auto-reset done envs: pusher, box and goal positions ~ U(-0.7, 0.7)^2 each (one draw [n,6]), velocities 0.
    Box and goal are resampled jointly; overlapping placements are allowed (penalty contact separates them)."""
    n = int(done.sum())
    if n:
        state = state.copy()
        xy = rng.uniform(-0.7, 0.7, size=(n, 6))
        fresh = np.zeros((n, 10))
        fresh[:, 0:2], fresh[:, 4:6], fresh[:, 8:10] = xy[:, 0:2], xy[:, 2:4], xy[:, 4:6]
        state[done] = fresh
    return state, np.where(done, 0, t)


def observe(state):
    """[p, v, box - p, u, goal - box, goal - p] as f32."""
    p, v, q, u, g = state[:, 0:2], state[:, 2:4], state[:, 4:6], state[:, 6:8], state[:, 8:10]
    return np.concatenate([p, v, q - p, u, g - q, g - p], axis=1).astype(np.float32)


# ----------------------------------------------------------------------------- networks
# params: one flat f32 vector. Packing order (row-major, x @ W + b):
#   actor  W1[obs,h] b1[h] W2[h,h] b2[h] W3[h,act] b3[act]  log_std[act]
#   critic W1[obs,h] b1[h] W2[h,h] b2[h] W3[h,1]   b3[1]

def layer_shapes(hidden):
    a = [(OBS_DIM, hidden), (hidden,), (hidden, hidden), (hidden,), (hidden, ACT_DIM), (ACT_DIM,), (ACT_DIM,)]
    c = [(OBS_DIM, hidden), (hidden,), (hidden, hidden), (hidden,), (hidden, 1), (1,)]
    return a + c


def unpack(params, hidden):
    views, off = [], 0
    for s in layer_shapes(hidden):
        n = int(np.prod(s))
        views.append(params[off:off + n].reshape(s))
        off += n
    return views


def init_params(hidden, rng):
    """nn.Linear default init (U(+-1/sqrt(fan_in)) per tensor, one draw each); actor output layer scaled by 0.01; log_std = 0."""
    parts = []
    for i, s in enumerate(layer_shapes(hidden)):
        if i == 6:
            parts.append(np.zeros(s, np.float32))
            continue
        fan_in = s[0] if len(s) == 2 else parts[-1].shape[0]
        bound = 1.0 / math.sqrt(fan_in)
        w = rng.uniform(-bound, bound, size=s).astype(np.float32)
        parts.append(w * np.float32(0.01) if i in (4, 5) else w)
    return np.concatenate([p.ravel() for p in parts])


def mlp(x, w1, b1, w2, b2, w3, b3):
    h1 = np.tanh(x @ w1 + b1)
    h2 = np.tanh(h1 @ w2 + b2)
    return h1, h2, h2 @ w3 + b3


LOG_2PI = math.log(2 * math.pi)


def policy_forward(params, obs, hidden):
    """Rollout forward: action mean [n, act], log_std [act], value [n]."""
    p = unpack(params, hidden)
    _, _, mean = mlp(obs, *p[:6])
    _, _, v = mlp(obs, *p[7:])
    return mean, p[6], v[:, 0]


def sample_action(mean, log_std, rng):
    """Diagonal Gaussian sample a = mean + std * eps (eps one standard_normal [n, act]); returns (action, log_prob)."""
    eps = rng.standard_normal(mean.shape).astype(np.float32)
    action = mean + np.exp(log_std) * eps
    logp = (-0.5 * eps * eps - log_std - 0.5 * LOG_2PI).sum(axis=1)
    return action, logp.astype(np.float32)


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
    ah1, ah2, mean = mlp(obs, *p[:6])
    ch1, ch2, v = mlp(obs, *p[7:])
    return mean, p[6], v[:, 0], ah1, ah2, ch1, ch2


def ppo_loss(mean, log_std, v, act, old_logp, adv, ret, hp):
    """Clipped PPO loss for one minibatch: (stats[loss, pg, v, entropy, approx_kl], dloss/dmean, dloss/dlog_std, dloss/dvalue)."""
    m = mean.shape[0]
    std = np.exp(log_std)
    z = (act - mean) / std
    newlogp = (-0.5 * z * z - log_std - 0.5 * LOG_2PI).sum(axis=1)
    entropy = (log_std + 0.5 * (1.0 + LOG_2PI)).sum()
    ratio = np.exp(newlogp - old_logp)
    if hp["norm_adv"]:
        adv = (adv - adv.mean()) / (adv.std(ddof=1) + 1e-8)
    c = hp["clip_coef"]
    pg1 = -adv * ratio
    pg2 = -adv * np.clip(ratio, 1 - c, 1 + c)
    pg_loss = np.maximum(pg1, pg2).mean()
    v_loss = 0.5 * ((v - ret) ** 2).mean()
    loss = pg_loss - hp["ent_coef"] * entropy + hp["vf_coef"] * v_loss

    inside = (ratio > 1 - c) & (ratio < 1 + c)
    dratio = np.where(pg1 >= pg2, -adv, -adv * inside) / m
    dnewlogp = (dratio * ratio)[:, None]
    dmean = dnewlogp * z / std
    dlog_std = (dnewlogp * (z * z - 1.0)).sum(axis=0) - hp["ent_coef"]
    dv = (hp["vf_coef"] / m) * (v - ret)
    approx_kl = ((ratio - 1) - np.log(ratio)).mean()
    stats = np.array([loss, pg_loss, v_loss, entropy, approx_kl], dtype=np.float32)
    return stats, dmean.astype(np.float32), dlog_std.astype(np.float32), dv.astype(np.float32)


def mlp_backward(params, obs, ah1, ah2, ch1, ch2, dmean, dlog_std, dv, hidden):
    """d(loss)/d(params) from the output gradients (same packing as params)."""
    aw1, ab1, aw2, ab2, aw3, ab3, _, cw1, cb1, cw2, cb2, cw3, cb3 = unpack(params, hidden)

    def back(x, h1, h2, w2, w3, dout):
        dw3 = h2.T @ dout
        db3 = dout.sum(axis=0)
        dz2 = (dout @ w3.T) * (1 - h2 * h2)
        dw2 = h1.T @ dz2
        db2 = dz2.sum(axis=0)
        dz1 = (dz2 @ w2.T) * (1 - h1 * h1)
        return [x.T @ dz1, dz1.sum(axis=0), dw2, db2, dw3, db3]

    grads = back(obs, ah1, ah2, aw2, aw3, dmean) + [dlog_std] + back(obs, ch1, ch2, cw2, cw3, dv[:, None])
    return np.concatenate([g.ravel() for g in grads]).astype(params.dtype)


def clip_grad_norm(grad, max_norm):
    """torch.nn.utils.clip_grad_norm_: g *= min(max_norm / (||g|| + 1e-6), 1)."""
    norm = np.sqrt((grad.astype(np.float32) ** 2).sum(dtype=np.float32))
    return grad * np.float32(min(max_norm / (norm + 1e-6), 1.0))


def adam_update(params, grad, m, v, step, lr, hp):
    """torch.optim.Adam update (step counts from 1)."""
    b1, b2, eps = hp["adam_b1"], hp["adam_b2"], hp["adam_eps"]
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
    act_buf = np.zeros((t_len, n, ACT_DIM), np.float32)
    logp_buf = np.zeros((t_len, n), np.float32)
    val_buf = np.zeros((t_len + 1, n), np.float32)
    rew_buf = np.zeros((t_len, n), np.float32)
    done_buf = np.zeros((t_len, n), np.float32)
    finished = []
    for t in range(t_len):
        obs = observe(st["state"])
        mean, log_std, value = policy_forward(st["params"], obs, h)
        action, logp = sample_action(mean, log_std, rng)
        state = physics_step(st["state"], action)
        ep_t = st["t"] + 1
        reward, terminated, truncated = reward_and_done(st["state"], state, ep_t)
        done = terminated | truncated
        st["ep_ret"] = st["ep_ret"] + reward
        for e in np.flatnonzero(done):
            finished.append((float(st["ep_ret"][e]), int(ep_t[e]), bool(terminated[e])))
        st["ep_ret"] = np.where(done, 0.0, st["ep_ret"]).astype(np.float32)
        st["state"], st["t"] = reset_done(state, ep_t, done, rng)
        obs_buf[t], act_buf[t], logp_buf[t], val_buf[t] = obs, action, logp, value
        rew_buf[t], done_buf[t] = reward, done
    _, _, val_buf[t_len] = policy_forward(st["params"], observe(st["state"]), h)
    adv, ret = gae(rew_buf, done_buf, val_buf, hp["gamma"], hp["lam"])

    lr = hp["lr"] * (1.0 - (it - 1.0) / hp["iters"]) if hp["anneal_lr"] else hp["lr"]
    batch = n * t_len
    mb = batch // hp["n_mb"]
    b_obs, b_act, b_logp = obs_buf.reshape(batch, OBS_DIM), act_buf.reshape(batch, ACT_DIM), logp_buf.reshape(batch)
    b_adv, b_ret = adv.reshape(batch), ret.reshape(batch)
    stats = None
    for _ in range(hp["epochs"]):
        perm = rng.permutation(batch)
        for s in range(0, batch, mb):
            i = perm[s:s + mb]
            mean, log_std, v, ah1, ah2, ch1, ch2 = mlp_forward_train(st["params"], b_obs[i], h)
            stats, dmean, dlog_std, dv = ppo_loss(mean, log_std, v, b_act[i], b_logp[i], b_adv[i], b_ret[i], hp)
            grad = mlp_backward(st["params"], b_obs[i], ah1, ah2, ch1, ch2, dmean, dlog_std, dv, h)
            grad = clip_grad_norm(grad, hp["max_grad_norm"])
            st["opt_step"] += 1
            st["params"], st["adam_m"], st["adam_v"] = adam_update(st["params"], grad, st["adam_m"], st["adam_v"], st["opt_step"], lr, hp)
    return st, finished, stats, lr


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-env", type=int, default=16)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--t-len", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--log-csv", default=None, help="per-iteration metrics CSV")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    hp = dict(seed=a.seed, n_env=a.n_env, t_len=a.t_len, iters=a.iters, hidden=a.hidden, epochs=a.epochs, n_mb=a.minibatches,
              lr=a.lr, anneal_lr=True, gamma=0.99, lam=0.95, clip_coef=0.2, ent_coef=0.0, vf_coef=0.5,
              max_grad_norm=0.5, adam_b1=0.9, adam_b2=0.999, adam_eps=1e-5, norm_adv=True)
    if (a.n_env * a.t_len) % a.minibatches:
        sys.exit("n_env * t_len must be divisible by --minibatches")

    rng = np.random.default_rng(a.seed)
    params = init_params(a.hidden, rng)
    state, t = reset_done(np.zeros((a.n_env, 10)), np.zeros(a.n_env, np.int64), np.ones(a.n_env, bool), rng)
    st = dict(state=state, t=t, params=params, adam_m=np.zeros_like(params), adam_v=np.zeros_like(params), opt_step=0,
              ep_ret=np.zeros(a.n_env, np.float32))

    log = None
    if a.log_csv:
        f = open(a.log_csv, "w", newline="")
        log = csv.writer(f)
        log.writerow(["iter", "global_step", "episodic_return", "episodic_length", "success_rate", "episodes",
                      "loss", "pg_loss", "v_loss", "entropy", "approx_kl", "lr", "sps"])
    t0 = time.perf_counter()
    for it in range(1, a.iters + 1):
        st, finished, stats, lr = train_iteration(st, it, hp, rng)
        step = it * a.n_env * a.t_len
        sps = step / (time.perf_counter() - t0)
        ret = np.mean([r for r, _, _ in finished]) if finished else float("nan")
        length = np.mean([l for _, l, _ in finished]) if finished else float("nan")
        succ = np.mean([s for _, _, s in finished]) if finished else float("nan")
        if log:
            log.writerow([it, step, f"{ret:.4f}", f"{length:.2f}", f"{succ:.3f}", len(finished)]
                         + [f"{x:.6g}" for x in stats] + [f"{lr:.6g}", f"{sps:.1f}"])
            f.flush()
        if not a.quiet and (it % 10 == 0 or it == 1):
            print(f"iter={it} global_step={step} episodic_return={ret:.2f} success={succ:.2f} loss={stats[0]:.4f} sps={sps:.0f}", flush=True)
    if log:
        f.close()


if __name__ == "__main__":
    main()
