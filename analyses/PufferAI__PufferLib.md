# PufferAI/PufferLib (5.0) — single-source C/CUDA RL trainer

## Overview
The 5.0 branch rewrote the Python trainer in C/CUDA. `src/pufferl.cu` (rollouts, vector env, graphs), `src/algo.cu` (minGRU policy, PPO loss, GAE, Muon), `ocean/<env>/<env>.h|.cu` (C or CUDA environments). The environment API is the four functions `puf_init/reset/step`, and in CUDA builds `Env*` is the device batch start address.

## Speed claims
No numbers in the README (the docs are at puffer.ai). Only a benchmark harness in the repository (tests/bench_*.cu).

## Techniques
1. **CUDA Graph over the whole horizon**: for a GPU env, `for t<H { forward; puf_step }` is recorded once and run once per rollout `cudaGraphLaunch` ([pufferl.cu](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/pufferl.cu) rollout_start). For a CPU env, only one policy step is in the graph.
2. **coop-lanes-obs-write**: the Breakout CUDA env uses 8 threads per env; only lane 0 does physics and frameskip, and after `__syncwarp()` the 8 lanes split the observation and write it coalesced ([breakout.cu](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/ocean/breakout/breakout.cu)). A comment forbids early return.
3. **gae-thread-per-row-vector-io**: `puff_advantage` uses one thread per row with a backward loop, 16-byte (`float4`/`uint4` = bf16×8) loads and stores, and segment unrolling ([algo.cu](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/algo.cu)).
```cpp
constexpr int ADV_VEC_WIDTH = 16 / (int)sizeof(precision_t);
float delta = rho_t * (next_r + gamma * next_v * nnt - v[i]);
lastlam = delta + gamma * lambda * c_t * lastlam * nnt;
```
4. **bf16-obs-storage**: observations are always bf16. On the CPU side, AVX2 `_mm256_srli_epi32` + `_mm_packus_epi32` truncate-convert 8 at a time ([pufferenv.h](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/pufferenv.h)).
5. **pinned-host-staging**: CPU env buffers are pinned with `cudaHostAlloc`.
6. **double-buffered-sampling**: one pthread per buffer, and envs inside a buffer are `omp parallel for schedule(static)`.
7. **side-streams**: the dW GEMM overlaps with dX using a side stream + event.
8. **deterministic-reduction**: shared-memory tree reduction; the PPO loss uses partials → single-block reduce.
9. **mingru-fused-scan**: fused scan of gate, highway and reset; the training scan rounds the state to the rollout storage precision to keep logprobs consistent.

## Verification and measurement
- `tests/test_c_advantage.cu`, `tests/craftax_parity.py` (comparison with the original), `tests/profile_kernels.cu` and `bench_*.cu`.
- Model/copy/env measured separately with cudaEvent inside the rollout; graph recording time is excluded from SPS.

## Anti-patterns and cautions
- Style guide (SKILL_ISSUES.md): preallocate all memory at init and allocate at run time rarely; a principle directly usable for performance.

## Sources
- https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/pufferl.cu
- https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/algo.cu
- https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/pufferenv.h
- https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/ocean/breakout/breakout.cu
