# 스레드→원소 매핑을 바꿔 워프 연속 주소 접근(병합) 만들기 (`coalesced-thread-mapping`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`, `uncoalesced-access`
- 사용 저장소: 2개

다른 이름: 성능 점검표 — 병합 접근 예제 / 스레드→원소 매핑을 바꿔 워프 연속 주소 접근(병합) 만들기

## 사례

### [gpu-mode/lectures](../../analyses/gpu-mode__lectures.md)

- 근거: [lecture_008/coalesce.cu · 병합/비병합 복사 비교](https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_008/coalesce.cu)
- 학습에 쓰는 법: 상태 배열 접근 점검 1순위

### [leimao/CUDA-GEMM-Optimization](../../analyses/leimao__CUDA-GEMM-Optimization.md)

- 근거: [src/00_non_coalesced_global_memory_access.cu · gemm_v00](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/src/00_non_coalesced_global_memory_access.cu), [src/01_coalesced_global_memory_access.cu · gemm_v01](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/src/01_coalesced_global_memory_access.cu), [https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/ · 10.2.1 Coalesced Access to Global Memory (High Priority)](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- 효과: claim: 0.278 → 1.72 TFLOPS (6.2배); source: README.md; conditions: RTX 3090 FP32 4096^3
- 학습에 쓰는 법: 환경 상태 배열을 개체 축이 threadIdx.x 쪽으로 오게 배치·인덱싱하는 첫 점검
- 함정: 코드는 같아 보여도 x/y 인덱스 하나 바꿈 — SASS 차이 없음, 하드웨어 병합 여부만 다름

