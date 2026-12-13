# Split large island constraints into splits (colors) that share no bodies (`large-island-split-batching`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `load-imbalance`, `lock-contention`
- Repositories: 1

Also known as: Split a large island's constraints into splits (colors) that share no bodies; threads grab an atomic 64-bit status (split|iteration|item) via fetch_add(batch size) so many threads iterate the same island

## Cases

### [jrouwe/JoltPhysics](../../analyses/jrouwe__JoltPhysics.md)

- Evidence: [Jolt/Physics/LargeIslandSplitter.cpp · LargeIslandSplitter::Splits::FetchNextBatch](https://github.com/jrouwe/JoltPhysics/blob/6c9f691d604c3395d2da896122f03f0b195684dd/Jolt/Physics/LargeIslandSplitter.cpp), [Jolt/Physics/LargeIslandSplitter.h · atomic<uint64> mStatus](https://github.com/jrouwe/JoltPhysics/blob/6c9f691d604c3395d2da896122f03f0b195684dd/Jolt/Physics/LargeIslandSplitter.h)
- Use in training: On CPU, even one large contact island (piles, pyramids) gets Gauss-Seidel iterations across many cores
- Pitfalls: Remaining constraints go to one non-parallel split (cNonParallelSplitIdx) handled by a single thread
- Pitfalls: The thread finishing the last batch advances the status to the next split/iteration (processed-count accumulation must come after the status read)

```
uint64 status = mStatus.load(memory_order_acquire);   // read first only, avoid excessive atomic ops
if (item >= split.GetNumItems()) return EStatus::WaitingForBatch;
uint64 status = mStatus.fetch_add(cBatchSize, memory_order_acquire);
```

