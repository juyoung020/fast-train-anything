# vllm-project/vllm — LLM 서빙 엔진 (v1)

## 개요
PagedAttention 으로 시작한 서빙 엔진. 지금(커밋 fde35c4)은 v1 엔진 하나로 정리되어 있고, 스케줄러는 "프리필/디코드 구분 없이 요청마다 num_computed_tokens 를 따라잡게 토큰을 배정"하는 단일 알고리즘이다. attention 은 FlashAttention·FlashInfer·Triton 백엔드로 위임하고, 엔진이 직접 가진 저수준 핵심은 **Marlin 양자화 GEMM**, **커스텀 all-reduce**, 원소별 커널(RMSNorm·캐시 기록)이다.

## 속도 주장
README·코드에서 고정 수치 주장은 확인하지 못함(벤치는 스크립트로 제공).

## 기법

### 1. 블록 KV 캐시 + 접두사 해시 (kv-cache)
- 병목: 시퀀스마다 최대 길이로 KV 를 잡으면 메모리 대부분이 빈 칸 → 배치가 작아짐.
- 구현: `vllm/v1/core/block_pool.py` BlockPool, `kv_cache_utils.py` hash_block_tokens. 블록 해시 = hash(부모 해시, 블록 토큰, extra_keys). 참조 수 0 블록은 free 큐에 남아 LRU 로 퇴출 후보가 되고, 같은 해시 요청이 오면 되살린다.
- 함정: 비암호 해시(xxhash)는 프로세스별 무작위 시드 → 인스턴스 간 공유 불가. 같은 내용 블록 중복 제거는 하지 않음(블록 id 고정 위해).
- 학습에 쓰는 법: GRPO 처럼 프롬프트 하나에 응답 n 개면 프롬프트 KV 를 한 번만 계산.

### 2. 연속 배칭 + 청크 프리필 (scheduling-batching)
- `scheduler.py` Scheduler.schedule: token_budget = max_num_scheduled_tokens, 긴 프리필은 long_prefill_token_threshold 로 자름. 블록이 모자라면 우선순위/마지막 요청을 선점.
- 학습에 쓰는 법: 길이가 제각각인 롤아웃에서 꼬리 지연 제거.

### 3. 버킷 CUDA Graph (launch-sync)
- `compilation/cuda_graph.py` CUDAGraphWrapper: batch_descriptor 를 키로 그래프 엔트리를 만들고 FULL/PIECEWISE 모드 선택. CUDAGraphLogging 이 패딩 전/후 토큰 수를 집계해 버킷 낭비를 보여 준다.

### 4. Marlin int4 GEMM — 레지스터·공유메모리 수준 요령 (quantization / async-pipelining)
- **LOP3 매직 역양자화** (`csrc/quantization/marlin/dequant.h`):
```cpp
const int EX = 0x64006400;              // fp16 지수 1024 를 OR 로 붙임
int lo = lop3<(0xf0 & 0xcc) | 0xaa>(q, LO, EX);   // (q & LO) | EX 를 한 명령
const int SUB = 0x64086408;             // 1024+8 을 빼서 대칭 영점 -8 까지 흡수
frag_b[0] = __hsub2(lo, SUB);
frag_b[1] = __hfma2(hi, MUL, ADD);      // 상위 니블은 /16 을 MUL 에 접음
```
  int8 은 PRMT(`__byte_perm`)로 바이트를 fp32 가수 자리에 꽂는다.
- **XOR 스위즐**: `transform_a` 가 (i % delta) ^ (row % 8) — 8 스레드의 16B 쓰기·읽기가 같은 뱅크를 안 밟음. 루프 완전 언롤로 변환 주소를 레지스터 배열에 미리 계산.
- **cp.async 다단 파이프라인**: `cp_async_wait<stages-2>()` — 레지스터 이중 버퍼 때문에 동시 적재는 stages-2. 파이프 길이를 짝수로 맞춰 주소 정적화.
- **stripe 분할**: 5 SM 에 3x3 타일을 "0 1 3 / 0 2 3 / 1 2 4"로 배분, k 가 갈라진 열만 `barrier_acquire`/`fence.acq_rel.gpu` 락으로 순차 전역 축약(fp32 옵션).
- 가중치는 `gptq_marlin_repack.cu` 로 미리 fragment 순서 재배치.

### 5. 커스텀 all-reduce (multi-device)
- `csrc/custom_all_reduce.cuh`: IPC 로 연 피어 버퍼를 직접 읽어 합침. 2 GPU 이거나 (≤4 GPU & <512KB) 또는 (≤8 GPU & <256KB) 면 1단, 아니면 reduce-scatter+all-gather 2단. `__launch_bounds__(512,1)`, 기본 36 블록.
- CUDA Graph 호환: 캡처 중엔 rank data 슬롯 주소만 인자로 박고, 캡처 뒤 IPC 핸들을 모아 슬롯을 채운다.
- 주소 순서를 바꾸지 않아 모든 rank 의 누적 순서가 같음 → 비트 동일.

### 6. 투기적 디코딩 거절 표본 (speculative-decoding)
- `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py` 의 Triton 커널들이 로짓 통계·잔여 질량·수락 판정을 GPU 에서 한다(u < rate, greedy 는 argmax 비교).

### 7. 비동기 출력 복사·벡터 적재
- `AsyncOutput`: copy_stream.wait_stream(main) 뒤 non_blocking .to("cpu") + 이벤트.
- `rms_norm_kernel`: vectorize_read_with_alignment(정렬 앞부분 스칼라, 나머지 벡터) + fp32 누적 + cub::BlockReduce.

## 검증·측정
- tests/v1/cudagraph/test_cudagraph_dispatch.py, benchmarks/benchmark_batch_invariance.py(배치 불변 비트 동일), benchmark_serving.py(TTFT/TPOT).

## 반면교사
- 버킷이 성기면 패딩 낭비 — 그래서 패딩 통계를 따로 찍는다.

## 출처
- https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/quantization/marlin/dequant.h
- https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/quantization/marlin/marlin_template.h
- https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/custom_all_reduce.cuh
- https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/layernorm_kernels.cu
- https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/v1/core/kv_cache_utils.py
- https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/v1/core/block_pool.py
- https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/v1/core/sched/scheduler.py
- https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/compilation/cuda_graph.py
- https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/v1/worker/gpu/async_utils.py
- https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py
