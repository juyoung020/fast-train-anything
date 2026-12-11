# llnl/sundials

## 개요
LLNL 적분기·비선형 솔버 스위트. 알고리즘(가변 차수 BDF/ARK)과 별개로, NVector 계층에서 GPU 실행을 다듬은 코드가 GPU 시뮬 고속화 재료.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| 없음 | - | 벤치 코드만 |

## 기법
1. **적분기 벡터 연산 융합** — `src/cvode/cvode_fused_gpu.cpp` (가중치 계산 4연산→1커널).
2. **다중 내적 1커널·1동기** — `src/nvector/cuda/nvector_cuda.cu::N_VDotProdMulti_Cuda`.
3. **핀 축소 버퍼 재사용** — `InitializeReductionBuffer`.
4. **블록대각 배치 QR** — `sunlinsol/cusolversp/sunlinsol_cusolversp_batchqr.cu`.
5. **야코비안 지연 재사용** — `cvode_impl.h` MSBP 20, `cvode_ls.c` msbj·dgmax.
6. **교체형 벡터 백엔드** — `src/nvector/*`.

## 검증·측정
- 회귀 테스트, `benchmarks/nvector/cuda` 벡터 연산 벤치.

## 반면교사
- 융합이 기본 꺼짐.

## 출처
- https://github.com/llnl/sundials/blob/312fc0f3684f27209ca9dc9249d194436eb41a7a/src/cvode/cvode_fused_gpu.cpp
- https://github.com/llnl/sundials/blob/312fc0f3684f27209ca9dc9249d194436eb41a7a/src/nvector/cuda/nvector_cuda.cu
- https://github.com/llnl/sundials/blob/312fc0f3684f27209ca9dc9249d194436eb41a7a/src/sunlinsol/cusolversp/sunlinsol_cusolversp_batchqr.cu
- https://github.com/llnl/sundials/blob/312fc0f3684f27209ca9dc9249d194436eb41a7a/src/cvode/cvode_impl.h
