# 형상·토폴로지별 타일·클러스터·스케줄 상위 5개 측정 후 C++ 설정 코드 생성 (`autotune-config-sweep`)

- 분류: `autotuning`
- 병목: `developer-time`, `low-occupancy`, `tensor-core-underuse`
- 사용 저장소: 8개

다른 이름: @triton.autotune — 문제 키별 Config(블록 크기·num_warps·num_stages) 측정·캐시, 가지치기 훅 / cutlass_profiler 로 커널 후보 전수 측정·검증 / 블록 크기·병렬 방식 조합마다 헤더를 생성하고 재빌드·실측(t/s)해 최적 설정 선택 / 블록 크기·스테이지·스레드·래스터화 조합을 병렬 컴파일·다중 GPU 측정으로 탐색(조기 종료 지원) / 아키텍처·타입별 튜닝 정책(threads_per_block, items_per_thread, load_modifier, 지연 상수) 표와 nvbench 기반 튜닝 인프라 / 청크 크기·감쇠 종류·K/V 를 key 로 한 autotune / 타일 상수 격자 탐색 자동 튜닝(유효 조건 사전 필터) / 형상·토폴로지별 타일·클러스터·스케줄 상위 5개 측정 후 C++ 설정 코드 생성

## 사례

### [NVIDIA/cccl](../../analyses/NVIDIA__cccl.md)

- 근거: [cub/cub/device/dispatch/tuning/tuning_scan.cuh · ScanLookbackPolicy / ScanLookaheadPolicy](https://github.com/NVIDIA/cccl/blob/4733e10ff67bb1aaeba9d76646ec21b5cf2a9946/cub/cub/device/dispatch/tuning/tuning_scan.cuh), [cub/benchmarks/CMakeLists.txt · 벤치·튜닝 빌드](https://github.com/NVIDIA/cccl/blob/4733e10ff67bb1aaeba9d76646ec21b5cf2a9946/cub/benchmarks/CMakeLists.txt)
- 학습에 쓰는 법: 리덕션·스캔은 직접 짜지 말고 CUB 장치/블록 프리미티브를 커널 안에서 호출

### [NVIDIA/cutlass](../../analyses/NVIDIA__cutlass.md)

- 근거: [media/docs/cpp/profiler.md · --warmup-iterations / --profiling-iterations / --verification-providers](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/media/docs/cpp/profiler.md)
- 학습에 쓰는 법: 학습에 쓸 GEMM 형상(M,N,K)을 프로파일러로 돌려 최적 커널 구성을 고정
- 함정: 기본 warmup 10회, 검증 공급자(cuBLAS 등) 대조를 켜 둔 채 비교

### [bytedance/flux](../../analyses/bytedance__flux.md)

- 근거: [docs/tuning_guide.md · --tune](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/docs/tuning_guide.md), [src/ag_gemm/tuning_config/config_ag_gemm_kernel_sm90_H800_tp8_nnodes1.cu · TuningConfigRegistry::add](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/src/ag_gemm/tuning_config/config_ag_gemm_kernel_sm90_H800_tp8_nnodes1.cu)
- 학습에 쓰는 법: 학습 형상이 고정이면 한 번 튜닝해 레지스트리에 등록, 이후 런타임 검색 없음.
- 함정: 설정은 GPU 종류·TP 크기·노드 수마다 별도 파일(H800 tp8 nnodes1 등)

### [fla-org/flash-linear-attention](../../analyses/fla-org__flash-linear-attention.md)

- 근거: [fla/ops/common/chunk_h.py · @triton.autotune(key=['BT','USE_G','USE_GK','USE_GV','STATE_V_FIRST','K','V'])](https://github.com/fla-org/flash-linear-attention/blob/761f54ea5d590c6295c4eed0385bdece666cbf89/fla/ops/common/chunk_h.py)
- 학습에 쓰는 법: 길이(T)는 key 에서 빼서 재튜닝 방지

### [microsoft/BitNet](../../analyses/microsoft__BitNet.md)

- 근거: [utils/tune_gemm_config.py · GemmTuner.test_configuration](https://github.com/microsoft/BitNet/blob/0b341e582afbf9e1011f24744b554c96a3477eb5/utils/tune_gemm_config.py)
- 학습에 쓰는 법: CPU 마다 캐시 크기가 달라 타일 상수를 실측 스윕으로 정한다
- 함정: 원래 설정 백업·복원(backup_config/restore_config)을 해야 튜닝 실패 시 빌드가 깨지지 않음

```
content += f"#define ROW_BLOCK_SIZE {row_block_size}\n"
content += f"#define COL_BLOCK_SIZE {col_block_size}\n"
content += f"#define PARALLEL_SIZE {parallel_size}\n"
```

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

### [tile-ai/tilelang](../../analyses/tile-ai__tilelang.md)

- 근거: [examples/gemm/example_gemm_autotune_early_stop.py · autotune](https://github.com/tile-ai/tilelang/blob/b24128c1e862baee0cfc6556d46c814cd16cd9f6/examples/gemm/example_gemm_autotune_early_stop.py)
- 학습에 쓰는 법: 형상별 최적 설정 자동 선택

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

