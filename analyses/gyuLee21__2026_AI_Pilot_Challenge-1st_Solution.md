# gyuLee21/2026_AI_Pilot_Challenge-1st_Solution

## Overview
The 1st-place solution of the 2026 AI Pilot Challenge (F-16 1v1 air combat, 16.67 ms period). JSBSim F-16 was generated as C code and ported to CUDA (FP64, one thread per aircraft). GPU PPO and a PFSP league were built on top. The submission is a hybrid of the policy plus CEM MPC, and the MPC uses a reduced C++ predictor.

## Speed claims
| Item | Value | Condition |
|---|---|---|
| FDM throughput | 48 M env-step/s | RTX 3070 Ti, FP64, 262k env (0.8 M aircraft-seconds/s) |
| Register cap 255→96 | Throughput +24 %, occupancy 17→42 % | `tests/profile_regcap.py` |
| Fused observation and reward kernel | RL step 3.68 ms (previously about 50 ms, 13.6×) | 4096 env |
| FP32 | 7.3× over FP64 | 43 ft drift over 6 s → not adopted |

## Techniques
- **codegen-from-model**: `cuda_fdm/gen/gen_c_fdm.py` generates `f16_gen.cuh` (`__constant__ double` table). The difference from host C is 0 ft.
- **register-cap-sweep** + **ptx-once-driver-jit-regcap**
  - `tests/cuda_rt.py` makes PTX only once with NVRTC.
  - The register cap is reloaded by changing only the `CU_JIT_MAX_REGISTERS` value of `cuModuleLoadDataEx`.
  - So a sweep over cap values works without recompiling with NVRTC for each value.
- **fused-obs-reward-reset**: `gen/obs_kernel.cu`. Results are compared against the CPU implementation to about 1e-13 (`tests/obs_reward_val.py`).
- **ic-pool-masked-reset**: `rl_env.py::_ensure_ic_pool` resets by gather from the initial-condition pool. The pitfall is that `nonzero().tolist()` remains on the first reset.
- **staggered-episode-start**: `_staggered_warmup` pre-advances each env by a random 0~255 steps.
- **gpu-resident-rollout**: `ppo_gpu.py::_alloc_rollout_buffers`.
- **fma-control**: matches the host result bit for bit with `--fmad=false`.
- **shifted-warm-start-mpc**: `planner.py::_shift_warm_start` interpolates and shifts the previous mean and standard deviation by one policy period and uses them as the starting point of the next plan. Candidate seeds come from the maneuver library, and the elite mean and variance are updated.
- **compute-budget-profile-ladder**: `_adapt_profile` steps down to a lighter profile when the planning time exceeds the budget, and back up when it is under 45 % of the budget.
- **latency-gated-model-size-search**: `MLP_SIZE_SEARCH.md`. Depth is searched first and width later. Only sizes that pass p99 under 50 ms and max under 100 ms on 1 CPU thread remain candidates.
- **hotloop-dead-compute-removal**: `tests/hotloop_val.py`.

## Verification and measurement
- The 6 s maneuver error against JSBSim is 0.036 ft, and GPU vs host C is 0 ft (`regression_test.py`).
- There are val_aero, val_fcs, finite_checks and rollout-finiteness tests.
- Occupancy is measured with `profile_kernel.py`.

## Anti-patterns
- FdmState is an 808 B AoS, so memory accesses are not coalesced.
- `states.copy_` is inside the benchmark loop.
- The cause of FP32 drift is the absolute ECI coordinates. Estimated: switching to relative coordinates would allow FP32.

## Use in training
The standard form of an air-combat GPU simulation. The order is generated kernels, fused observation and reward, GPU reset, and register sweep. For real-time submission it uses model-size search with a latency gate and budget-adaptive MPC.

## Sources
- https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/tests/cuda_rt.py
- https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/tests/profile_regcap.py
- https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/gen/obs_kernel.cu
- https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/rl_env.py
- https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/controllers/mpc/release/src/mpc/planner.py
- https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/MLP_SIZE_SEARCH.md
