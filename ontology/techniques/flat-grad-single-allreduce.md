# multi_gpu_grad_sync='flat_allreduce' selects a flat-gradient all_reduce instead of DDP (`flat-grad-single-allreduce`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `launch-overhead`
- Repositories: 2

Also known as: cat all parameter gradients into one flat buffer for a single all_reduce / multi_gpu_grad_sync='flat_allreduce' selects flat gradient all_reduce instead of DDP

## Cases

### [Denys88/rl_games](../../analyses/Denys88__rl_games.md)

- Evidence: [rl_games/common/a2c_common.py · multi_gpu_grad_sync ('ddp' | 'flat_allreduce'), setup_multi_gpu](https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/rl_games/common/a2c_common.py)
- Use in training: For small policy nets, flat all_reduce can be simpler and faster

```
self.multi_gpu_grad_sync = config.get('multi_gpu_grad_sync', 'ddp')
```

### [vwxyzjn/cleanrl](../../analyses/vwxyzjn__cleanrl.md)

- Evidence: [cleanrl/ppo_atari_multigpu.py · batch allreduce ops block (torch.cat then dist.all_reduce)](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_atari_multigpu.py)
- Effect: claim: About 30% faster than ppo_atari.py (same sample efficiency); source: docs/rl-algorithms/ppo.md; conditions: same hardware
- Use in training: In multi-GPU training of small policy networks, flatten directly instead of using DDP buckets
- Pitfalls: For small RL models, dozens of per-parameter all_reduces make latency dominate - they must be bundled

```
all_grads = torch.cat(all_grads_list)
dist.all_reduce(all_grads, op=dist.ReduceOp.SUM)
param.grad.data.copy_(all_grads[offset : offset + param.numel()].view_as(param.grad.data) / args.world_size)
```

