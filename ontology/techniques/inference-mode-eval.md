# Run eval and rollout under inference_mode to remove autograd recording cost (`inference-mode-eval`)

- Category: `postprocessing-reduction`
- Bottleneck: `host-sync`, `postprocessing-cost`
- Repositories: 1

Also known as: Eval loop with torch.inference_mode + device-resident accumulation (reward, length, done mask)

## Cases

### [google-deepmind/mujoco_playground](../../analyses/google-deepmind__mujoco_playground.md)

- Evidence: [mujoco_playground/_src/benchmark.py · evaluate](https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/mujoco_playground/_src/benchmark.py)
- Use in training: Accumulate eval episode stats in GPU tensors and read once at the end.
- Pitfalls: in eval, use torch_compile_mode only on cuda

```
cumulative_rewards = torch.zeros(n_eval, dtype=torch.float32, device=device_str)
with torch.inference_mode():
  actions = policy(obs)
```

