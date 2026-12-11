# sgl-project/sglang — RadixAttention 서빙 엔진

## 개요
vLLM 과 같은 급의 서빙 엔진. 차별점은 (1) 기수 트리 접두사 캐시와 접두사 우선 스케줄, (2) CPU 스케줄링을 GPU 계산과 겹치는 오버랩 루프, (3) HiCache 계층 KV, (4) JIT 로 빌드하는 자체 커널 묶음(`python/sglang/kernels`). RL 학습 프레임워크(verl, slime 등)의 롤아웃 엔진으로 많이 쓰인다.

## 속도 주장
코드에서 고정 수치 주장 없음.

## 기법
1. **RadixAttention** — `radix_cache.py`: RadixKey.match 가 페이지 단위로 내림한 공통 접두사 길이를 돌려주고 TreeNode.lock_ref 로 사용 중 노드 보호. 퇴출 정책은 `evict_policy.py` 의 LRU/LFU/FIFO/MRU 전략 클래스로 교체.
2. **접두사 우선 스케줄** — `schedule_policies/policy.py` LPM, DFS_WEIGHT.
3. **오버랩 루프** — `scheduler.py` event_loop_overlap: 이전 배치 결과 처리(pop_and_process)를 다음 배치 런치 뒤로 미룸. 다음 입력 토큰은 `future_map.output_tokens_buf[batch.req_pool_indices]` 로 GPU 에서 gather → 표본 토큰의 GPU→CPU→GPU 왕복 제거. 복사 스트림은 별도 우선순위 스트림.
4. **HiCache** — `kvcacheio/hicache.cuh`:
```cpp
asm volatile("ld.global.L1::no_allocate.v2.b32 {%0,%1},[%2];" ...);
```
   한 번 지나가는 KV 쓰기 되돌림 트래픽이 L1 을 오염시키지 않게 함. 전송 그룹은 128B 정렬일 때만 벡터 경로.
5. **L2 벌크 프리페치** — `speculative/l2_prefetch.cuh`: (주소, 바이트) 표를 받아 스레드마다 `cp.async.bulk.prefetch.L2.global`.
6. **MoE 정렬** — `moe/moe_align_kernel.cu` moe_align_single_cta_kernel: 스레드 하나=배정 하나, 공유메모리 히스토그램 atomicAdd 로 랭크를 레지스터에 쥔 채 워프 inclusive_sum → 워프 0 이 워프 합 스캔 → 블록 크기 패딩 오프셋 계산.
7. 디코드 CUDA Graph 러너(`decode_cuda_graph_runner.py`), 투기 디코딩용 그래프 러너 다수.

## 학습에 쓰는 법
- RL 롤아웃: 같은 프롬프트 n 샘플 → 접두사 공유 + LPM. 오버랩 루프 패턴은 환경 스텝 루프에도 그대로(다음 행동을 GPU 버퍼에서 바로 입력으로).

## 검증
- test/registered/unit/managers/test_schedule_policy.py 등 단위 테스트.

## 반면교사
- 비시간적 적재를 32비트 조각으로 쪼개면 힌트 소실(주석).

## 출처
- https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/srt/mem_cache/radix_cache.py
- https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/srt/mem_cache/evict_policy.py
- https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/srt/managers/scheduler.py
- https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/srt/managers/overlap_utils.py
- https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/srt/managers/schedule_policies/policy.py
- https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/kernels/jit/csrc/kvcacheio/hicache.cuh
- https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/kernels/jit/csrc/speculative/l2_prefetch.cuh
- https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/kernels/jit/csrc/moe/moe_align_kernel.cu
