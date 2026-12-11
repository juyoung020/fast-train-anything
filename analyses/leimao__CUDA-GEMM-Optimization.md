# leimao/CUDA-GEMM-Optimization — GEMM 계층 타일링 단계별 사다리

## 개요
Lei Mao 블로그 "CUDA Matrix Multiplication Optimization" 짝 코드. V00(비병합)부터 V07(WMMA)까지 한 단계에 한 요령만 바꿔 RTX 3090에서 잰다. siboehm 블로그(별도 기록 siboehm/SGEMM_CUDA)와 같은 사다리를 FP16까지 늘린 판. 모든 크기에 정확하고 all_close로 cuBLAS와 대조한다.

## 속도 주장 (RTX 3090, 4096³)
| 단계 | FP32 TFLOPS | FP16 TFLOPS |
|---|---|---|
| cuBLAS | 24.60 | 138.96 |
| V00 비병합 | 0.28 | 0.28 |
| V01 병합 | 1.72 | 1.73 |
| V02 블록 타일 | 2.66 | 2.47 |
| V03 1D 스레드 타일 | 8.91 | 8.68 |
| V04 2D 스레드 타일 vec | 15.03 | 22.90 |
| V05 전치+vec | 19.67 | 27.96 |
| V06 워프 타일+vec | 20.16 | 28.46 |
| V07 WMMA+vec | - | 55.03 |
저자 주의: 측정마다 최대 25% 변동.

## 기법
1. **coalesced-thread-mapping**: x/y 인덱스 교환만으로 6.2배. Best Practices Guide 10.2.1(High Priority) 근거.
2. **hierarchical-tiling-block-warp-thread**: 블록 타일 smem, 워프 타일, 스레드 타일 외적. 모든 크기 템플릿 상수 + static_assert.
3. **vectorized-128bit-loads**: int4 reinterpret + A 타일 smem 전치. 스레드 타일이 작을 땐 역효과(V03 8.9 → 4.0).
4. **smem-double-buffer-warp-split**: 2단 smem + 스레드 절반 적재/절반 계산. 표에 수치 없음.
5. **tensor-core-mma-fragments**: WMMA로 FP16 2배지만 cuBLAS의 40% — 공급 파이프라인(cp.async, 스위즐, 다단) 없이는 텐서코어가 굶는다는 반면교사.
6. **effective-bandwidth-metric**, **measure-warmup-batch-sync**: profile_utils.cuh.

## 검증
all_close(abs_tol, rel_tol) vs cuBLAS, 임의 크기.

## 학습에 쓰는 법
작은 정책망 커널을 직접 짤 때 V01→V04→V06 순서가 레지스터·smem 재사용을 쌓는 체크리스트.

## 출처
- https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/src/06_2d_block_tiling_2d_warp_tiling_2d_thread_tiling_matrix_transpose_vectorized_memory_access_double_buffered.cu
- https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/include/profile_utils.cuh
- https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/README.md
- https://leimao.github.io/article/CUDA-Matrix-Multiplication-Optimization/
