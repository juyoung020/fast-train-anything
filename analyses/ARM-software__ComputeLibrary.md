# ARM-software/ComputeLibrary

## 개요
Arm 공식 CV/ML 라이브러리. arm_gemm 이 후보 커널을 비용 모델로 고르는 구조가 핵심.

## 기법
### 비용 모델 커널 선택 (`cost-model-kernel-selection`)
`gemm_interleaved.hpp` `estimate_cycles`:
```cpp
float mac_cycles     = total_macs / params.kernel_macs_cycle;
float prepare_cycles = prepare_bytes / params.prepare_bytes_cycle;
float merge_cycles   = merge_bytes / params.merge_bytes_cycle;
if (parallelism_available < args._maxthreads) total_cycles *= maxthreads / parallelism_available;
```
`gemm_fp32.cpp` 의 후보 목록(지원 여부·비용·생성 람다) 중 최소 비용 선택. 병렬로 나눌 수 없는 축만 있는 커널은 스레드 수 비례 벌점.

### 코어별 성능 표 (`microarch-tuned-kernel-variants`)
`a64_hybrid_fp32_mla_6x16.hpp`: A53 1.43, A55r1 2.986, A73 2.56, A510 3.88, V1 13.43 MAC/cycle. A55 전용 판.

### 캐시 기반 블록 (`cache-size-tile-selection`): k 블록 = L1/2 기준, x 블록 = L2×0.9.
### bf16 MMLA fast_mode (`matrix-extension-outer-product`) — 결과 변경형, 정확도 확인 필요.
### 간접 합성곱 (`indirection-buffer-conv`) — `gemm_hybrid_indirect.hpp`.

## 학습에 쓰는 법
측정 자동튜닝 전, 장비 처리량 표 + 단순 비용식으로 경로를 즉시 고르는 패턴.

## 출처
- https://github.com/ARM-software/ComputeLibrary/blob/aa3b40f2d77f9c2cc3a395ecd958ce726be906d4/src/core/NEON/kernels/arm_gemm/gemm_interleaved.hpp
- https://github.com/ARM-software/ComputeLibrary/blob/aa3b40f2d77f9c2cc3a395ecd958ce726be906d4/src/core/NEON/kernels/arm_gemm/gemm_fp32.cpp
- https://github.com/ARM-software/ComputeLibrary/blob/aa3b40f2d77f9c2cc3a395ecd958ce726be906d4/src/core/NEON/kernels/arm_gemm/kernels/a64_hybrid_fp32_mla_6x16.hpp
