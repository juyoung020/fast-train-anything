# Lock-free queue on a fixed-size freelist (counter-tagged 64-bit pointers against ABA), semaphore waits, wake only as many as jobs (`lockfree-job-queue`)

- Category: `thread-sync-reduction`
- Bottleneck: `lock-contention`, `thread-oversubscription`
- Repositories: 1

Also known as: Lock-free queue over a fixed-size free list (64-bit pointer with counter to prevent ABA), semaphore for waiting, wake only as many threads as jobs

## Cases

### [jrouwe/JoltPhysics](../../analyses/jrouwe__JoltPhysics.md)

- Evidence: [Jolt/Core/JobSystemThreadPool.cpp · JobSystemThreadPool::QueueJobInternal / Dequeue](https://github.com/jrouwe/JoltPhysics/blob/6c9f691d604c3395d2da896122f03f0b195684dd/Jolt/Core/JobSystemThreadPool.cpp)
- Use in training: In CPU parallel sim and rollout workers, use a lock-free queue instead of a mutex queue and wake only as many threads as needed
- Pitfalls: Fails when exceeding the free-list size (cMaxJobs); designed upper bound

```
if (tail_node.mNext.compare_exchange_weak(next, sMakePointer(node_index, sGetCount(next) + 1), release, relaxed))
    mTail.compare_exchange_strong(tail, sMakePointer(node_index, sGetCount(tail) + 1), release, relaxed);
// "Node could be deleted but since we used a fixed freelist, the memory is still accessible"
mSemaphore.Release(min(inNumJobs, (uint)mThreads.size()));   // wake only as many as needed
```

