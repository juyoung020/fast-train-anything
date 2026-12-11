# google/ruy

## 개요
TFLite 기본 CPU GEMM. 작은/중간 행렬·int8 지향. 스레드 동기화 최소화 설계가 백미.

## 기법
### 원자 카운터 + 선예약 (`dynamic-work-queue-threads`) — `ruy/trmul.cc`
```cpp
int block_id = thread_id_;
while (block_id < num_blocks) {
  const int next_block_id = atomic_block_id_->fetch_add(1, std::memory_order_relaxed);
  EnsurePacked(...); params_->RunKernel(...);
  block_id = next_block_id;
}
```
다음 블록을 계산 전에 예약해 원자 연산 지연이 계산 뒤에 숨는다. 락 없음.

### 협력적 지연 패킹 (`lazy-cooperative-packing`)
블록마다 패킹 상태를 CAS 로 kInProgress 로 바꾼 스레드가 패킹. "패킹 단계 → 배리어 → 계산" 구조가 사라진다. weak CAS 는 64B 예약 단위 거짓 공유로 거짓 실패가 잦아 strong 사용. 스레드 로컬 플래그로 원자 연산 대부분 생략.

### 프랙털 블록 순회 (`fractal-block-traversal`) — `ruy/block_map.cc`: 로컬 캐시 초과 → Z/U, LLC 초과 → Hilbert.
### 1비트 튜닝 (`microarch-tuned-kernel-variants`) — `ruy/tune.h`.
### 사전 패킹 캐시 (`offline-weight-repack`) — `ruy/prepacked_cache.h`.

## 학습에 쓰는 법
- 워커 작업 분배: 뮤텍스 큐 → 원자 카운터 + 선예약.
- 단계 사이 배리어를 "필요할 때 처음 도착한 스레드가 준비" 로 대체.
- LSTM 정책 롤아웃의 가중치 패킹 캐시.

## 출처
- https://github.com/google/ruy/blob/922de128296c181e812eba5a1038898e04b51253/ruy/trmul.cc
- https://github.com/google/ruy/blob/922de128296c181e812eba5a1038898e04b51253/ruy/block_map.cc
- https://github.com/google/ruy/blob/922de128296c181e812eba5a1038898e04b51253/ruy/tune.h
