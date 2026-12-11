# deepseek-ai/DeepEP 분석

커밋 091d508330867de3e77c00c2c1afda14bb6e1219 (V2.6)

## 개요
MoE 전문가 병렬 all-to-all(dispatch: 토큰을 전문가 GPU 로, combine: 결과를 원래 GPU 로 모아 가중합). V2 에서 NVSHMEM 백엔드를 버리고 **NCCL Gin**(장치측 통신 API)으로 갈아탔고, 커널은 **DeepJIT** 로 런타임 컴파일한다. 요구: Hopper 이상, NVLink(노드 내), RDMA(노드 간).

## 속도 주장
현재 README 에 고정 수치 표 없음(V1 표는 V2.5 에서 문서와 함께 제거).

## 기법
### 1. GPU 가 직접 RDMA 발행 (gpu-initiated-rdma)
`impls/ep/dispatch.cuh`: 워프 하나를 채널로 보고 `get_qp_mode` 로 QP 를 배정, `comm::NCCLGin` 객체로 `put`(데이터)·`put_value`(카운터)를 커널에서 바로 낸다. 호스트 프록시 스레드·커널 경계가 없어 지연이 작다.

### 2. TMA 대량 복사 + 캐시 힌트 (tma-cache-hint-evict-first)
`common/ptx.cuh`:
```cpp
// 적재: 곧 버려질 데이터 → L2 evict_first
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint
// 저장: 곧 쓰일 데이터 → evict_normal
cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint
// combine 감산은 TMA 감산 저장
cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32
```
토큰 하나(hidden 바이트)를 공유메모리로 한 명령에 올리고 mbarrier 로 완료를 기다린다.

### 3. L1 미할당 비일관 적재 (l1-no-allocate-streaming-load)
`ld.L1::no_allocate.L2::cache_hint.global.nc.v4.s32` — 한 번 읽는 데이터가 L1 을 오염시키지 않게. 신호는 `ld.acquire.sys` / `st.release.sys` / `red.release.sys.global.add` 로 메모리 순서를 최소 비용으로 보장.

### 4. 워프 역할 분담 (warp-role-specialization)
notify 워프는 토큰별 목적지 랭크 수를 세고 `warp_inclusive_sum` 으로 prefix sum 후 카운터를 원격에 쓴다. dispatch 워프는 동시에 토큰을 TMA 로 적재·전송.

### 5. 해석적 SM·QP 수 (analytic-sm-qp-count)
자동 튜닝 대신 토폴로지와 통신량으로 SM·QP 수를 계산(`get_theoretical_num_sms`). 통신이 SM 을 먹으므로 계산 커널 몫을 보장하려는 것.

### 6. 지연 에필로그 겹치기 (deferred-epilogue-overlap) / FP8 dispatch (low-precision-communication)
`defer_epilogue=True` + `async_with_compute_stream=True` → `EventOverlap` 반환, `.wait()` 에서 에필로그 실행. dispatch 는 FP8+스케일 튜플 입력 지원.

### 7. JIT + 스필 거부 (nvrtc-runtime-cache)
`EP_JIT_CHECK_NO_SPILLS`, `EP_JIT_CHECK_NO_LOCAL_MEMORY` 로 스필 있는 커널 자체를 거부할 수 있다 — 레지스터 수준 품질을 빌드 조건으로 만드는 좋은 예.

## 검증
tests/ep, tests/bucket 등 기능별 스크립트.

## 반면교사
PyTorch 텐서 ↔ 통신 버퍼 복사(SM 낭비) — V2 에서 제거.

## 학습에 쓰는 법
소비자 GPU 단일 노드에서는 직접 못 쓰지만, (1) 크기가 데이터 의존인 통신은 장치측에서, (2) 큰 연속 이동은 TMA, (3) 일회성 적재는 L1 미할당, (4) 스필 0 을 빌드 게이트로 — 네 원리는 시뮬 커널에도 그대로 적용된다.

## 출처
- https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/README.md
- https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/deep_ep/include/deep_ep/common/ptx.cuh
- https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/deep_ep/include/deep_ep/impls/ep/dispatch.cuh
- https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/csrc/buffers/ep.hpp
