# Fused observation, reward, termination, and reset kernel (`fused-obs-reward-reset`)

- Category: `training-loop`
- Bottleneck: `branch-divergence`, `launch-overhead`, `memory-roundtrip`, `python-overhead`
- Repositories: 3

Also known as: Fuse observation, reward and termination into one kernel (replacing dozens of tensor ops) / Isaac Gym tasks compute reward, cost and reset for all environments in batch with torch.jit.script functions and torch.where / Remove the du zero-initialization kernel and have the volume kernel write directly (set)

## Cases

### [PKU-Alignment/safety-gymnasium](../../analyses/PKU-Alignment__safety-gymnasium.md)

- Evidence: [safety_gymnasium/tasks/safe_isaac_gym/envs/tasks/ShadowHandOver_Safe_joint.py · compute_hand_reward (@torch.jit.script) / compute_cost](https://github.com/PKU-Alignment/safety-gymnasium/blob/ae966e511b9927f06b39c727ca5c650136a4e696/safety_gymnasium/tasks/safe_isaac_gym/envs/tasks/ShadowHandOver_Safe_joint.py), [safety_gymnasium/tasks/safe_isaac_gym/utils/torch_jit_utils.py · compute_heading_and_up / compute_rot (@torch.jit.script)](https://github.com/PKU-Alignment/safety-gymnasium/blob/ae966e511b9927f06b39c727ca5c650136a4e696/safety_gymnasium/tasks/safe_isaac_gym/utils/torch_jit_utils.py)
- Use in training: Compute the constrained-RL cost signal through the same GPU tensor path and masks as the reward
- Pitfalls: reset_buf.nonzero() is a host sync (dynamic size)

```
self.cost_buf = torch.where(actions[:, 4] < -0.5, torch.ones_like(self.cost_buf), self.cost_buf)
env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
```

### [gyuLee21/2026_AI_Pilot_Challenge-1st_Solution](../../analyses/gyuLee21__2026_AI_Pilot_Challenge-1st_Solution.md)

- Evidence: [cuda_fdm/gen/obs_kernel.cu · obs_reward kernel](https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/gen/obs_kernel.cu), [cuda_fdm/tests/obs_reward_val.py · CPU match 1e-13](https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/tests/obs_reward_val.py)
- Effect: claim: RL step 3.68 ms vs ~50 ms (13.6x); source: cuda_fdm/gen/obs_kernel.cu; conditions: 4096 env
- Use in training: Observation/reward computation often takes longer than the sim; fuse them into kernels together.
- Pitfalls: keep the 1e-13 comparison against the CPU reference as a test

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- Evidence: [src/solvers/dg_gpu.jl · calc_volume_integral!(backend::Backend, ...) comment](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dg_gpu.jl), [src/solvers/dgsem_p4est/dg_3d_gpu.jl · set_node_vars! instead of add_to_node_vars!](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dgsem_p4est/dg_3d_gpu.jl)
- Use in training: Instead of zeroing a buffer and accumulating, let the first writing kernel overwrite to save 1 kernel and 1 memory round trip

```
# we can significantly improve the performance on GPUs by avoiding
# launching an additional kernel for this memory reset. Thus, specialized
# GPU volume kernels write directly into the existing `du` array
```

