# tangency-labs/fieldcraft — a pure-Rust structure, heat and fluid solver (relevance: core)

## Overview
A modeler that takes parametric parts and produces verified results. It has automatic hexahedral and tetrahedral meshing, nonlinear implicit and explicit FEA, heat transfer, and lattice Boltzmann (LBM) CFD. The performance core is two things. (1) `crates/lbm-gpu`: a wgpu/WGSL f32 backend (3,211 shader lines). (2) `crates/solver`: a parallel sparse direct solver whose results are bit-identical regardless of the number of threads. The CPU f64 path is taken as ground truth, and the GPU is compared with a per-quantity tolerance.

## Speed claims (docs/manual/fluid/gpu.md, average of three runs, TRT)
| Device | Case | In-place (AA) MLUPS | Two-buffer MLUPS |
|---|---|---|---|
| RTX 4090, Vulkan | periodic 128³ | 3897 | 2578 |
| RTX 4090 | sphere 128³ | 3572 | 2441 |
| GB10, Vulkan | periodic 128³ | 1224 | 656 |
| M4 Max, Metal | periodic 128³ | 1364 | 937 |
| M4 Max real-use solve (1.18e9 updates) | CPU f64 65 M/s | GPU 328 M/s (about 5x) | |

- The two-buffer method is limited by memory bandwidth at about 0.8 TB/s on a 4090. So halving the bytes makes it faster by the same amount right away.
- Regularized collision is -14~20 % and hrr collision -34~36 % (because the speed pass reads 76 B more).
- Runs of under 10 thousand steps fall well short of the table numbers because they read the force history every step.

## Techniques
1. **AA in-place streaming** (`aa-inplace-streaming`, `lbm.wgsl::collide`): one buffer alternates the address rules for even and odd steps. A thread writes only to addresses it read, so there is no race condition. 152 B per cell update (304 B for the two-buffer method), and at 128³ one 152 MiB buffer is saved.
   Pitfall: the boundary-link rule must save the original value first in the gather pass and write it in the scatter pass. Otherwise it overwrites the post-collision value that another link will read.
2. **Deviation-stored FP32** (`deviation-storage-fp32`): store h_q = f_q − w_q instead of f_q, and T − T0 for temperature. The values are small, so the f32 significant digits are spent where they are actually needed (Krüger 2017 §13.3.4). Pitfall: for small differences of two large forces such as drag, the relative error grows to 2~6e-5.
3. **Specializing shaders with override constants**: AA_MODE, MRT, SMAGORINSKY, SA, WG (workgroup size) and the like are handled by pipeline specialization instead of run-time ifs.
4. **Batched submission and on-device feedback**: submit up to 64 steps at a time and check divergence at the end of the batch. Fan-curve feedback (`fan_partials` → `fan_update`) runs every step on the device, and readback happens only on request (16 B per zone).
5. **Bit identity independent of the thread count**: PANEL=64 and TILE=64 fix the operation order, and the other constants (BATCH_BYTES, etc.) only divide the work. `tests/speed.rs` asserts that the `to_bits()` result is the same with 1, 3, 4 threads and all threads.
6. **Measured tuning constants**: the basis for BATCH_BYTES of 32 MB is in the documentation. Measured with 8 models (57k~918k unknowns) and an i7-13700KF, 8 MB gives 7~15 % and 32 MB a further 3~9 %. At 1 thread, batching is turned off (7.31 s → 6.79 s). Values within 1 % of noise between two runs are treated as equal and the median is chosen.
7. **Up-front memory budget**: `lbm/src/memory.rs` sums bytes per cell by array, and rejects against the upper bound and the machine limit before allocating. The rejection message states what to change. The factorization size is also checked against the upper bound before allocation.
8. **No silent skipping** (`throughput.rs::admit_gpu`): if a required device is missing or the setup fails, the benchmark is recorded as a failure rather than a pass. Skipping based on the error message alone is also forbidden.
9. **Driver-bug workaround**: NVIDIA GB10 driver 580.159 miscompiles loops with the `c_q` condition. So the neighbors are written out as ±x, ±y, ±z.

## Verification and measurement
- `lbm-gpu/tests/verification.rs`: compared with the CPU result for all collision operators and both layouts. The tolerances are velocity 2e-5, density 1e-6, wall force 5e-5, and mass drift under 1e-6.
- Running twice on the same device must give bit-identical results. The shear-wave decay rate matches the linear analytic solution within 4.2e-7.
- `lbm/tests/benchmark.rs`: compares the drag, lift and pressure difference of Schäfer–Turek 2D-1 against the published ranges. `tests/oracle` has 784 cases compared with theoretical solutions.
- Throughput measurement: the pipeline creation time is printed separately, and profile-mode throughput is not used as the representative value. LES variants are run alternately in separate processes and the median taken.

## Anti-patterns
- Reading back at every step in short runs erases the GPU gain (31~82 M/s at 3,200 steps).
- Throughput with the timestamp profile turned on is not representative.

## Use in training
For an RL environment with grid-based physics, the following can be taken over as is.
- Convert bandwidth-bound kernels to in-place updates.
- Store f32 state as deviations.
- Read the flag only once after a batch of K steps.
- Compute the memory budget in advance before deciding the number of environments.
- Fix the reduction order so results are bit-reproducible even when the number of workers changes.

## Sources
- https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/crates/lbm-gpu/src/lbm.wgsl
- https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/docs/manual/fluid/gpu.md
- https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/docs/manual/structural/linear-solvers.md
- https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/crates/lbm/src/memory.rs
- https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/crates/lbm-gpu/tests/throughput.rs
- https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/crates/solver/tests/speed.rs
