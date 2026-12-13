# Write reward terms into a preallocated [N, terms] buffer via out=, allocation-free sum(out=)/add_(alpha=dt), skip zero-weight terms (`preallocated-out-reductions`)

- Category: `memory-layout`
- Bottleneck: `launch-overhead`, `memory-capacity`
- Repositories: 1

Also known as: Write reward terms into a preallocated [N, terms] buffer with out= and sum allocation-free via sum(out=)·add_(alpha=dt); skip zero-weight terms

## Cases

### [isaac-sim/IsaacLab](../../analyses/isaac-sim__IsaacLab.md)

- Evidence: [source/isaaclab/isaaclab/managers/reward_manager.py · RewardManager.compute](https://github.com/isaac-sim/IsaacLab/blob/fc1f5ea4b6066913c85529761e748186f255189b/source/isaaclab/isaaclab/managers/reward_manager.py)
- Use in training: Use out= and in-place ops so reward/observation managers do not create new tensors each step
- Pitfalls: Several small kernels per term — with many terms fusion (jit/compile) pays off more (estimated)

```
if term_cfg.weight == 0.0: self._step_reward[:, term_idx] = 0.0; continue
torch.mul(value, term_cfg.weight, out=step_reward)
torch.sum(self._step_reward, dim=1, out=self._reward_buf).mul_(dt)
self._episode_sum_buf.add_(self._step_reward, alpha=dt)
```

