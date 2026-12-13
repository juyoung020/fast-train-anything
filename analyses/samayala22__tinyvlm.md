# samayala22/tinyvlm

- Commit `6e731a0b`, C++/CUDA/ISPC, 4 stars. VLM, UVLM and harmonic-balance HBVLM aeroelastic solvers.
- relevance: core: a case of writing the same physics kernels for two backends, ISPC (CPU SIMD) and CUDA.

## Speed claims
| Claim | Source | Condition |
|---|---|---|
| "Kernel achieves 32% of theoretical peak performance with 3.32 IPC and 85% of compute throughput" | `vlm_backend_cuda_kernels.cuh` comment | kernel_influence, GPU and size not stated |

## Techniques
### 1. Influence-matrix kernel (`thread-per-entity`, `compile-time-dims`, `shared-memory-stencil-cache`, `soa-layout`)
```cuda
template<i32 X, i32 Y=1, i32 Z=1>
__global__ void __launch_bounds__(X*Y*Z) kernel_influence(...) {
  if (j >= n || i >= m) return;
  __shared__ float sharedCollocX[X]; ...
  if (threadIdx.y == 0) { sharedCollocX[threadIdx.x] = collocs[0*collocs_ld + i]; ... }
  cg::this_thread_block().sync();
  // Tried to put them in shared memory but got worse L1 hit rate.
```
- Only the evaluation points and normals (common to block columns) go in shared memory, with vertices in L1. The author's experiment: putting vertices in shared memory too worsens the L1 hit rate.
- Pitfall (estimated): the early return is before the sync, so there is a risk of sync mismatch in boundary blocks.

### 2. Symmetry inside the kernel (`symmetry-in-kernel`)
- `kernel_symmetry`: the evaluation point y is flipped and Biot-Savart is evaluated once more → only half the wing is unknown.

### 3. ISPC SIMD + Taskflow (`ispc-simd-kernels`, `task-graph-executor`)
- `vlm_backend_cpu_kernels.ispc` uniform/varying overloads, `vlm_backend_cpu.cpp` `graph.for_each_index` + condition nodes. On the CUDA side too, Taskflow orders kernel launches.

### 4. cuSOLVER LU (`dense-lu-cusolver`), FP32 (`fp32-default`)
- The work buffer is initialized once. But info is copied to the host (synchronization) on every factorize/solve. Validation of the RCUT FP32 threshold is a TODO.

### 5. Harmonic balance (`harmonic-balance-periodic`), dual-number AD (`forward-mode-dual-ad`)
- `lib/libhbvlm.cpp::build_scaled_fourier_series`, `headeronly/tinyad.hpp`.

## Verification
- Elliptic-wing analytic solution (`tests/vlm_elliptic_coeffs.cpp`), Theodorsen (`tests/uvlm_theodorsen.cpp`), unit tests. CI (Linux/Windows) builds.

## Anti-patterns
- Host synchronization at every LU, default stream pinned, streams created but unused.

## Sources
- https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh
- https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cuda/src/vlm_backend_cuda_solvers.cu
- https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cuda/src/vlm_backend_cuda.cu
- https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cpu/src/vlm_backend_cpu_kernels.ispc
- https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cpu/src/vlm_backend_cpu.cpp
- https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/lib/libhbvlm.cpp
- https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/tests/vlm_elliptic_coeffs.cpp
