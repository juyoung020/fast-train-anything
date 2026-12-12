# estimate_cycles = MAC/kernel_macs_cycle + 패킹 바이트/prepare_bytes_cycle + 병합 바이트/merge_byte… (`cost-model-kernel-selection`)

- 분류: `autotuning`
- 병목: `instruction-throughput`, `load-imbalance`
- 사용 저장소: 1개

다른 이름: estimate_cycles = MAC/kernel_macs_cycle + 패킹 바이트/prepare_bytes_cycle + 병합 바이트/merge_bytes_cycle, 병렬도가 스레드 수보다 작으면 비례 벌점 — 후보 중 최소 비용 커널 선택

## 사례

### [ARM-software/ComputeLibrary](../../analyses/ARM-software__ComputeLibrary.md)

- 근거: [src/core/NEON/kernels/arm_gemm/gemm_interleaved.hpp · GemmInterleaved::estimate_cycles](https://github.com/ARM-software/ComputeLibrary/blob/aa3b40f2d77f9c2cc3a395ecd958ce726be906d4/src/core/NEON/kernels/arm_gemm/gemm_interleaved.hpp), [src/core/NEON/kernels/arm_gemm/gemm_fp32.cpp · GemmImplementation 후보 목록 (is_supported / cycle_estimate / instantiate 람다)](https://github.com/ARM-software/ComputeLibrary/blob/aa3b40f2d77f9c2cc3a395ecd958ce726be906d4/src/core/NEON/kernels/arm_gemm/gemm_fp32.cpp)
- 학습에 쓰는 법: 정책망 형태(배치·은닉)에 따라 GEMM 경로를 측정 없이 즉시 고르는 비용 모델 — 측정 자동튜닝 전 기본값
- 함정: 표에 없는 새 코어는 기본값 → 선택이 틀릴 수 있음

```
float mac_cycles     = static_cast<float>(total_macs) / params.kernel_macs_cycle;
float prepare_cycles = static_cast<float>(prepare_bytes) / params.prepare_bytes_cycle;
float merge_cycles   = static_cast<float>(merge_bytes) / params.merge_bytes_cycle;
float parallelism_available = static_cast<float>(iceildiv(args._Msize, strategy::out_height()) * args._nbatches) * 0.9f;
if (parallelism_available < args._maxthreads) {
    total_cycles *= (static_cast<float>(args._maxthreads) / parallelism_available);
```

