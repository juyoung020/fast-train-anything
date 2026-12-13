# Clear GPU memory and caches between benchmarks to remove cross-measurement interference (`clear-memory-between-benchmarks`)

- Category: `measurement`
- Bottleneck: `measurement-error`, `memory-capacity`
- Repositories: 1

Also known as: Between benches, gc + torch.cuda.empty_cache + ipc_collect + wp.synchronize, run in separate processes

## Cases

### [google-deepmind/mujoco_playground](../../analyses/google-deepmind__mujoco_playground.md)

- Evidence: [mujoco_playground/_src/benchmark.py · clear_gpu_memory](https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/mujoco_playground/_src/benchmark.py)
- Use in training: When running benches of many envs/configs back to back, keep memory residue out of the next measurement.

```
gc.collect()
if torch.cuda.is_available():
  torch.cuda.empty_cache(); torch.cuda.ipc_collect()
wp.synchronize()
```

