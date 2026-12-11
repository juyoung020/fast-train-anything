# samayala22/tinyvlm

- 커밋 `6e731a0b`, C++/CUDA/ISPC, 별 4. VLM·UVLM·조화균형 HBVLM 공탄성 솔버.
- relevance: core — 같은 물리 커널을 ISPC(CPU SIMD)와 CUDA 두 백엔드로 짠 사례.

## 속도 주장
| 주장 | 출처 | 조건 |
|---|---|---|
| "Kernel achieves 32% of theoretical peak performance with 3.32 IPC and 85% of compute throughput" | `vlm_backend_cuda_kernels.cuh` 주석 | kernel_influence, GPU·크기 미기재 |

## 기법
### 1. 영향행렬 커널 (`thread-per-entity`, `compile-time-dims`, `shared-memory-stencil-cache`, `soa-layout`)
```cuda
template<i32 X, i32 Y=1, i32 Z=1>
__global__ void __launch_bounds__(X*Y*Z) kernel_influence(...) {
  if (j >= n || i >= m) return;
  __shared__ float sharedCollocX[X]; ...
  if (threadIdx.y == 0) { sharedCollocX[threadIdx.x] = collocs[0*collocs_ld + i]; ... }
  cg::this_thread_block().sync();
  // Tried to put them in shared memory but got worse L1 hit rate.
```
- 평가점·법선(블록 열 공통)만 공유메모리, 정점은 L1. 저자 실험: 정점까지 공유메모리면 L1 적중률 악화.
- 함정(추정): early return이 sync 앞이라 경계 블록 sync 불일치 위험.

### 2. 대칭을 커널 안에서 (`symmetry-in-kernel`)
- `kernel_symmetry`: 평가점 y를 뒤집어 한 번 더 Biot-Savart → 반쪽 날개만 미지수.

### 3. ISPC SIMD + Taskflow (`ispc-simd-kernels`, `task-graph-executor`)
- `vlm_backend_cpu_kernels.ispc` uniform/varying 오버로드, `vlm_backend_cpu.cpp` `graph.for_each_index` + 조건 노드. CUDA 쪽도 Taskflow로 커널 런치 순서화.

### 4. cuSOLVER LU (`dense-lu-cusolver`), FP32 (`fp32-default`)
- 작업버퍼 init 1회. 단 factorize/solve마다 info를 호스트로 복사(동기화). RCUT FP32 임계값 검증 TODO.

### 5. 조화균형 (`harmonic-balance-periodic`), 이중수 AD (`forward-mode-dual-ad`)
- `lib/libhbvlm.cpp::build_scaled_fourier_series`, `headeronly/tinyad.hpp`.

## 검증
- 타원익 해석해(`tests/vlm_elliptic_coeffs.cpp`), Theodorsen(`tests/uvlm_theodorsen.cpp`), 단위 테스트. CI(Linux/Windows) 빌드.

## 반면교사
- LU마다 호스트 동기화, 기본 스트림 고정, 스트림 만들어 놓고 미사용.

## 출처
- https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh
- https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cuda/src/vlm_backend_cuda_solvers.cu
- https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cuda/src/vlm_backend_cuda.cu
- https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cpu/src/vlm_backend_cpu_kernels.ispc
- https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cpu/src/vlm_backend_cpu.cpp
- https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/lib/libhbvlm.cpp
- https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/tests/vlm_elliptic_coeffs.cpp
