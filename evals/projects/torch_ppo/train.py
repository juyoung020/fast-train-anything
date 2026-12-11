#!/usr/bin/env python3
"""CartPole-v1 + PPO in PyTorch: the way most users write it (CleanRL ppo.py style).

torch.nn actor/critic (nn.Sequential of nn.Linear + Tanh, default nn.Linear init), torch.optim.Adam,
torch.distributions.Categorical sampling, torch.randperm minibatches and nn.utils.clip_grad_norm_.
The vectorized CartPole runs on torch tensors on the same device as the networks (CUDA when available,
--cpu forces CPU); resets draw torch.rand. Every random draw comes from the torch global RNG seeded with
torch.manual_seed(seed).

Usage: python train.py --seed 0 --iters 150 [--log-csv run.csv] [--cpu]
"""
import argparse
import csv
import math
import time

import torch
import torch.nn as nn
from torch.distributions import Categorical

GRAVITY = 9.8
MASSCART = 1.0
MASSPOLE = 0.1
TOTAL_MASS = MASSCART + MASSPOLE
LENGTH = 0.5
POLEMASS_LENGTH = MASSPOLE * LENGTH
FORCE_MAG = 10.0
TAU = 0.02
THETA_LIMIT = 12 * 2 * math.pi / 360
X_LIMIT = 2.4
MAX_STEPS = 500
OBS_DIM = 4
N_ACT = 2


# ----------------------------------------------------------------------------- environment (torch, on device)

def env_step(state, t, action):
    """state [n,4] f32, t [n] i64, action [n] i64 -> (next state, t + 1, reward [n], done [n] bool)."""
    x, x_dot, theta, theta_dot = state.unbind(1)
    force = torch.where(action == 1, FORCE_MAG, -FORCE_MAG)
    costheta, sintheta = torch.cos(theta), torch.sin(theta)
    temp = (force + POLEMASS_LENGTH * theta_dot * theta_dot * sintheta) / TOTAL_MASS
    thetaacc = (GRAVITY * sintheta - costheta * temp) / (LENGTH * (4.0 / 3.0 - MASSPOLE * costheta * costheta / TOTAL_MASS))
    xacc = temp - POLEMASS_LENGTH * thetaacc * costheta / TOTAL_MASS
    nxt = torch.stack([x + TAU * x_dot, x_dot + TAU * xacc, theta + TAU * theta_dot, theta_dot + TAU * thetaacc], dim=1)
    t = t + 1
    done = (nxt[:, 0].abs() > X_LIMIT) | (nxt[:, 2].abs() > THETA_LIMIT) | (t >= MAX_STEPS)
    return nxt, t, torch.ones_like(x), done


def env_reset(state, t, done):
    """Envs with done get a fresh state ~ U(-0.05, 0.05)^4 and t = 0 (one torch.rand for all envs)."""
    fresh = torch.rand(state.shape, device=state.device) * 0.1 - 0.05
    return torch.where(done[:, None], fresh, state), torch.where(done, torch.zeros_like(t), t)


# ----------------------------------------------------------------------------- agent

class Agent(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.critic = nn.Sequential(nn.Linear(OBS_DIM, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.actor = nn.Sequential(nn.Linear(OBS_DIM, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, N_ACT))

    def get_value(self, x):
        return self.critic(x).squeeze(-1)

    def get_action_and_value(self, x, action=None):
        logits = self.actor(x)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(x).squeeze(-1)


def ppo_loss(newlogprob, entropy, newvalue, mb_logprob, mb_adv, mb_ret, mb_val, clip_coef, ent_coef, vf_coef):
    logratio = newlogprob - mb_logprob
    ratio = logratio.exp()
    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
    pg_loss = torch.max(-mb_adv * ratio, -mb_adv * torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef)).mean()
    v_clipped = mb_val + torch.clamp(newvalue - mb_val, -clip_coef, clip_coef)
    v_loss = 0.5 * torch.max((newvalue - mb_ret) ** 2, (v_clipped - mb_ret) ** 2).mean()
    ent = entropy.mean()
    approx_kl = ((ratio - 1) - logratio).mean()
    return pg_loss - ent_coef * ent + vf_coef * v_loss, pg_loss, v_loss, ent, approx_kl


def collect_rollout(agent, env, args, device):
    """t_len vectorized steps with the current policy; env = dict(state, t, ep_ret)."""
    n, T = args.n_env, args.t_len
    obs = torch.zeros((T, n, OBS_DIM), device=device)
    actions = torch.zeros((T, n), dtype=torch.long, device=device)
    logprobs = torch.zeros((T, n), device=device)
    rewards = torch.zeros((T, n), device=device)
    dones = torch.zeros((T, n), device=device)
    values = torch.zeros((T, n), device=device)
    finished = []
    for step in range(T):
        obs[step] = env["state"]
        with torch.no_grad():
            action, logprob, _, value = agent.get_action_and_value(env["state"])
        state, t, reward, done = env_step(env["state"], env["t"], action)
        env["ep_ret"] = env["ep_ret"] + reward
        for e in torch.nonzero(done).flatten().tolist():
            finished.append(float(env["ep_ret"][e]))
        env["ep_ret"] = torch.where(done, torch.zeros_like(env["ep_ret"]), env["ep_ret"])
        env["state"], env["t"] = env_reset(state, t, done)
        actions[step], logprobs[step], values[step], rewards[step], dones[step] = action, logprob, value, reward, done.float()
    with torch.no_grad():
        next_value = agent.get_value(env["state"])
    return dict(obs=obs, actions=actions, logprobs=logprobs, rewards=rewards, dones=dones, values=values, next_value=next_value), finished


def compute_gae(rewards, dones, values, next_value, gamma, lam):
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    last = torch.zeros_like(next_value)
    for t in reversed(range(T)):
        nv = next_value if t == T - 1 else values[t + 1]
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * nv * nonterminal - values[t]
        last = delta + gamma * lam * nonterminal * last
        adv[t] = last
    return adv, adv + values


def ppo_update(agent, optimizer, roll, args):
    with torch.no_grad():
        adv, ret = compute_gae(roll["rewards"], roll["dones"], roll["values"], roll["next_value"], args.gamma, args.lam)
    b_obs = roll["obs"].reshape(-1, OBS_DIM)
    b_act, b_logp = roll["actions"].reshape(-1), roll["logprobs"].reshape(-1)
    b_adv, b_ret, b_val = adv.reshape(-1), ret.reshape(-1), roll["values"].reshape(-1)
    batch = b_obs.shape[0]
    mb = batch // args.minibatches
    stats = None
    for _ in range(args.epochs):
        perm = torch.randperm(batch, device=b_obs.device)
        for s in range(0, batch, mb):
            i = perm[s:s + mb]
            _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[i], b_act[i])
            loss, pg, vl, ent, kl = ppo_loss(newlogprob, entropy, newvalue, b_logp[i], b_adv[i], b_ret[i], b_val[i],
                                             args.clip_coef, args.ent_coef, args.vf_coef)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
            optimizer.step()
            stats = [loss.item(), pg.item(), vl.item(), ent.item(), kl.item()]
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-env", type=int, default=8)
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--t-len", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip-coef", type=float, default=0.2)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--cpu", action="store_true", help="run on CPU even when CUDA is available")
    ap.add_argument("--log-csv", default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    agent = Agent(args.hidden).to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)
    n = args.n_env
    state, t = env_reset(torch.zeros((n, OBS_DIM), device=device), torch.zeros(n, dtype=torch.long, device=device),
                         torch.ones(n, dtype=torch.bool, device=device))
    env = dict(state=state, t=t, ep_ret=torch.zeros(n, device=device))

    log = None
    if args.log_csv:
        f = open(args.log_csv, "w", newline="")
        log = csv.writer(f)
        log.writerow(["iter", "global_step", "episodic_return", "episodes", "loss", "pg_loss", "v_loss", "entropy", "approx_kl", "lr", "sps"])
    t0 = time.perf_counter()
    for it in range(1, args.iters + 1):
        lr = args.lr * (1.0 - (it - 1.0) / args.iters)
        optimizer.param_groups[0]["lr"] = lr
        roll, finished = collect_rollout(agent, env, args, device)
        stats = ppo_update(agent, optimizer, roll, args)
        step = it * n * args.t_len
        sps = step / (time.perf_counter() - t0)
        ret = sum(finished) / len(finished) if finished else float("nan")
        if log:
            log.writerow([it, step, f"{ret:.4f}", len(finished)] + [f"{x:.6g}" for x in stats] + [f"{lr:.6g}", f"{sps:.1f}"])
            f.flush()
        if not args.quiet and (it % 10 == 0 or it == 1):
            print(f"iter={it} global_step={step} episodic_return={ret:.2f} loss={stats[0]:.4f} sps={sps:.0f}", flush=True)
    if log:
        f.close()


if __name__ == "__main__":
    main()
