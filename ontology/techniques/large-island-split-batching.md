# 큰 섬의 제약을 물체를 공유하지 않는 split(색)들로 나누고 (`large-island-split-batching`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `load-imbalance`, `lock-contention`
- 사용 저장소: 1개

다른 이름: 큰 섬의 제약을 물체를 공유하지 않는 split(색)들로 나누고, 원자 64비트 상태(split|iteration|item)를 fetch_add(배치 크기)로 받아 여러 스레드가 같은 섬을 반복

## 사례

### [jrouwe/JoltPhysics](../../analyses/jrouwe__JoltPhysics.md)

- 근거: [Jolt/Physics/LargeIslandSplitter.cpp · LargeIslandSplitter::Splits::FetchNextBatch](https://github.com/jrouwe/JoltPhysics/blob/6c9f691d604c3395d2da896122f03f0b195684dd/Jolt/Physics/LargeIslandSplitter.cpp), [Jolt/Physics/LargeIslandSplitter.h · atomic<uint64> mStatus](https://github.com/jrouwe/JoltPhysics/blob/6c9f691d604c3395d2da896122f03f0b195684dd/Jolt/Physics/LargeIslandSplitter.h)
- 학습에 쓰는 법: CPU 에서 하나의 큰 접촉 섬(더미·피라미드)도 여러 코어가 Gauss-Seidel 반복
- 함정: 남은 제약은 비병렬 split(cNonParallelSplitIdx) 하나로 한 스레드가 처리
- 함정: 마지막 배치를 끝낸 스레드가 다음 split/iteration 으로 상태를 넘김(처리 수 누적이 상태 읽기 뒤여야 함)

```
uint64 status = mStatus.load(memory_order_acquire);   // 먼저 읽기만 — 원자 연산 남발 방지
if (item >= split.GetNumItems()) return EStatus::WaitingForBatch;
uint64 status = mStatus.fetch_add(cBatchSize, memory_order_acquire);
```

