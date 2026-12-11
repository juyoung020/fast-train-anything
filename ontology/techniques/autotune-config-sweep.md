# 타일 상수 격자 탐색 자동 튜닝(유효 조건 사전 필터) (`autotune-config-sweep`)

- 분류: `autotuning`
- 병목: `developer-time`, `low-occupancy`
- 사용 저장소: 3개 · 씨앗 목록에 없는 새 기법

다른 이름: @triton.autotune — 문제 키별 Config(블록 크기·num_warps·num_stages) 측정·캐시, 가지치기 훅 / cutlass_profiler 로 커널 후보 전수 측정·검증 / 타일 상수 격자 탐색 자동 튜닝(유효 조건 사전 필터)

## 사례

### [NVIDIA/cutlass](../../analyses/NVIDIA__cutlass.md)

- 근거: [media/docs/cpp/profiler.md · --warmup-iterations / --profiling-iterations / --verification-providers](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/media/docs/cpp/profiler.md)
- 학습에 쓰는 법: 학습에 쓸 GEMM 형상(M,N,K)을 프로파일러로 돌려 최적 커널 구성을 고정
- 함정: 기본 warmup 10회, 검증 공급자(cuBLAS 등) 대조를 켜 둔 채 비교

### [siboehm/SGEMM_CUDA](../../analyses/siboehm__SGEMM_CUDA.md)

- 근거: [scripts/kernel_10_autotuner.sh · BK_VALUES..NUM_THREADS_VALUES 루프](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/scripts/kernel_10_autotuner.sh)
- 효과: claim: 9번 자동 튜닝 19721.0 GFLOP/s (6번 18237.3); source: README.md; conditions: A6000
- 학습에 쓰는 법: 커스텀 커널의 블록·타일 상수는 손으로 고르지 말고 제약 필터 + 격자 측정으로 장비별로 고른다
- 함정: 최적 상수는 GPU 마다 다름(runner.cu 에 A100용·A6000용 상수가 따로 있음)
- 함정: 조합 수가 수천 개라 빌드 시간이 지배적

```
if ! (( (BN / WN) * (BM / WM) == NUM_WARPS )); then continue; fi
if ! (( (WM * WN) % (WARPSIZE * TM * TN * WN_ITER) == 0 )); then continue; fi
# 통과한 조합만 sed 로 runner.cu 상수 치환 → 빌드 → 측정
```

### [triton-lang/triton](../../analyses/triton-lang__triton.md)

- 근거: [python/triton/runtime/autotuner.py · Autotuner.__init__ (prune_configs_by, perf_model, top_k, restore_value, reset_to_zero, cache_results)](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/triton/runtime/autotuner.py), [python/tutorials/06-fused-attention.py · keep (causal 이면 BLOCK_M >= BLOCK_N 만)](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/06-fused-attention.py)
- 학습에 쓰는 법: 가변 배치·시퀀스 길이를 버킷으로 묶어 key 로 쓰고 cache_results 로 재실행 시 재튜닝 제거
- 함정: 제자리 갱신 커널은 restore_value/reset_to_zero 를 지정하지 않으면 튜닝 반복이 결과를 오염
- 함정: key 에 형상 인자를 너무 많이 넣으면 형상이 바뀔 때마다 재튜닝(학습 중 가변 길이 주의)

```
@triton.autotune(configs=list(filter(keep, configs)),
                 key=["N_CTX", "HEAD_DIM", "FP8_OUTPUT", "warp_specialize"], ...)
# prune_configs_by = {'perf_model': ..., 'top_k': ..., 'early_config_prune': ...}
```

