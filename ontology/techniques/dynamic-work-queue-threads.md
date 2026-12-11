# 블록 id 를 atomic fetch_add(relaxed) 로 가져가되 '다음 블록 예약을 현재 블록 계산 전에' 해서 원자 연산 지연을 숨김, 첫 블록은 스레드 id (`dynamic-work-queue-threads`)

- 분류: `thread-sync-reduction`
- 병목: `load-imbalance`, `lock-contention`
- 사용 저장소: 2개

다른 이름: 뮤텍스 보호 카운터로 요소를 하나씩 꺼내는 동적 스레드 스케줄링, 요소 버퍼는 스레드별 사전 할당 / 블록 id 를 atomic fetch_add(relaxed) 로 가져가되 '다음 블록 예약을 현재 블록 계산 전에' 해서 원자 연산 지연을 숨김, 첫 블록은 스레드 id

## 사례

### [google/ruy](../../analyses/google__ruy.md)

- 근거: [ruy/trmul.cc · TrMulTask::Run](https://github.com/google/ruy/blob/922de128296c181e812eba5a1038898e04b51253/ruy/trmul.cc)
- 학습에 쓰는 법: 환경 워커·리플레이 처리 스레드의 작업 분배를 뮤텍스 큐 대신 원자 카운터 + 선예약으로

```
int block_id = thread_id_;
while (block_id < num_blocks) {
  // Reserve the next block to handle, hiding the latency of this atomic op.
  const int next_block_id = atomic_block_id_->fetch_add(1, std::memory_order_relaxed);
  ...
  EnsurePacked(block, start, end, tuning);
  params_->RunKernel(tuning, start, end);
  block_id = next_block_id;
}
```

### [smdogroup/tacs](../../analyses/smdogroup__tacs.md)

- 근거: [src/TACSAssembler_thread.cpp · TACSAssembler::schedPthreadJob, assembleRes_thread](https://github.com/smdogroup/tacs/blob/3bd1f4dfc415aec3e58a2dec3d48219cb393635c/src/TACSAssembler_thread.cpp)
- 학습에 쓰는 법: CPU 다중 환경 수집에서 비용이 고르지 않은 환경을 정적 분할 대신 큐로 분배
- 함정: 전역 잔차 더하기에 tacs_mutex 잠금 → 스레드 늘수록 경합
- 함정: 요소 하나 단위 꺼내기라 스케줄링 오버헤드가 요소 비용 대비 클 수 있음

```
if (assembler->numCompletedElements < total_size) {
  *index = assembler->numCompletedElements;
  assembler->numCompletedElements += 1;
}
// To avoid allocating memory inside the element loop ...
```

