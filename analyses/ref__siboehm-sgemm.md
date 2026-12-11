# 참고 문서: How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance (Simon Boehm)

출처: https://siboehm.com/articles/22/CUDA-MMM (코드 기록: siboehm__SGEMM_CUDA.yaml, 영역 01)

## 단계별 수치(A6000, 4092², FP32 GFLOPS, 괄호는 cuBLAS 대비)
1. naive 309 (1.3 %)
2. 전역 메모리 병합 1986. 대역폭 15 → 110 GB/s. threadIdx.x를 연속 열에 대응시킨다.
3. smem 캐시 블로킹 2980. 레지스터 37개, 점유율 66 %, MIO 스톨이 지배.
4. 1D 블록타일링 8475(BM=BN=64, BK=8, TM=8). 스레드가 여러 출력을 맡아 smem 적재당 연산이 는다.
5. 2D 블록타일링 15972(128/8/8). 레지스터 외적.
6. 벡터화 18237. As를 전치 저장하면 LDS.128로 읽힌다. 전역은 float4.
9. 자동 튜닝 19721. A6000 최적 128/128/16/8/8, A100은 64/64/16/4/4로 GPU마다 다르다.
10. 워프타일링 21779 (93.7 %). 워프 단위 타일로 레지스터 캐시 지역성을 높인다.
- 블록 스위즐은 L2 적중률이 이미 약 80 %라 도움이 안 됐다.

## 연결된 기법
- coalesced-thread-mapping, hierarchical-tiling-block-warp-thread, vectorized-128bit-loads → leimao__CUDA-GEMM-Optimization.yaml
