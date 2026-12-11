# 고정 크기 프리리스트 위 락 없는 큐(카운터 붙인 64비트 포인터로 ABA 방지), 대기는 세마포어, 작업 수만큼만 깨우기 (`lockfree-job-queue`)

- 분류: `thread-sync-reduction`
- 병목: `lock-contention`, `thread-oversubscription`
- 사용 저장소: 1개

## 사례

### [jrouwe/JoltPhysics](../../analyses/jrouwe__JoltPhysics.md)

- 근거: [Jolt/Core/JobSystemThreadPool.cpp · JobSystemThreadPool::QueueJobInternal / Dequeue](https://github.com/jrouwe/JoltPhysics/blob/6c9f691d604c3395d2da896122f03f0b195684dd/Jolt/Core/JobSystemThreadPool.cpp)
- 학습에 쓰는 법: CPU 병렬 시뮬·롤아웃 워커에서 mutex 큐 대신 락 없는 큐와 필요한 수만큼만 깨우기
- 함정: 프리리스트 크기(cMaxJobs) 초과 시 실패 — 상한 설계

```
if (tail_node.mNext.compare_exchange_weak(next, sMakePointer(node_index, sGetCount(next) + 1), release, relaxed))
    mTail.compare_exchange_strong(tail, sMakePointer(node_index, sGetCount(tail) + 1), release, relaxed);
// "Node could be deleted but since we used a fixed freelist, the memory is still accessible"
mSemaphore.Release(min(inNumJobs, (uint)mThreads.size()));   // 필요한 만큼만 깨움
```

