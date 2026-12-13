# haosulab/ManiSkill — GPU-parallel manipulation simulation and benchmark

## Overview
ManiSkill3 on SAPIEN (PhysX GPU backend). The core value is an integration layer where "simulation buffers = torch tensors" so observation, reward and reset all finish on the GPU.

## Speed claims
| Source | Value | Condition |
|---|---|---|
| README | RGBD+segmentation 30,000+ FPS | RTX 4090, scene not stated |
| README | 100x faster real-world policy evaluation | Baseline ambiguous |
| docs performance_benchmarking.md | Mostly faster than Isaac Lab and uses less memory | CartPole, raster vs ray tracing (unfairness stated) |

## Techniques
1. **Zero-copy tensor views**: `px.cuda_rigid_body_data.torch()`, `query.cuda_impulses.torch()`: simulation memory goes straight into torch.
2. **Bulk apply/fetch per step**: `_gpu_apply_all` (8 kinds: pose, qpos, qvel, qf, target) → simulation → `_gpu_fetch_all` (at most once per step). Order is enforced with `_needs_fetch` assert.
3. **Partial reset mask**: `_reset_mask[env_idx] = True`, per-env batched RNG (aimed at matching CPU/GPU results).
4. **GPU batched rendering**: camera poses are linked to GPU pose indices, and all envs are rasterized at once.
5. **Preset PhysX GPU memory**: `gpu_memory_config` per task.

## Use in training
When a simulation engine exposes GPU buffers, always build observations as zero-copy views and write state with bulk synchronization at step boundaries. Record GPU memory too when measuring (headroom for the replay buffer).

## Anti-patterns
- Two applies in a row = undefined behavior.

## Sources
- https://github.com/haosulab/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/envs/scene.py
- https://github.com/haosulab/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/envs/sapien_env.py
- https://github.com/haosulab/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/examples/benchmarking/profiling.py
- https://github.com/haosulab/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/docs/source/user_guide/additional_resources/performance_benchmarking.md
