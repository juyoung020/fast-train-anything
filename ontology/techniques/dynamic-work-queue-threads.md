# Fetch block ids with atomic fetch_add (relaxed), reserving the next block before computing the current one to hide atomic latency (`dynamic-work-queue-threads`)

- Category: `thread-sync-reduction`
- Bottleneck: `load-imbalance`, `lock-contention`
- Repositories: 2

Also known as: Dynamic thread scheduling that takes elements one at a time with a mutex-protected counter, with element buffers preallocated per thread / Grab block ids via atomic fetch_add (relaxed), reserving 'the next block before computing the current one' to hide atomic latency; first block is the thread id

## Cases

### [google/ruy](../../analyses/google__ruy.md)

- Evidence: [ruy/trmul.cc · TrMulTask::Run](https://github.com/google/ruy/blob/922de128296c181e812eba5a1038898e04b51253/ruy/trmul.cc)
- Use in training: Distribute env worker and replay processing thread work via atomic counter + pre-reservation instead of a mutex queue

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

- Evidence: [src/TACSAssembler_thread.cpp · TACSAssembler::schedPthreadJob, assembleRes_thread](https://github.com/smdogroup/tacs/blob/3bd1f4dfc415aec3e58a2dec3d48219cb393635c/src/TACSAssembler_thread.cpp)
- Use in training: In CPU multi-environment collection, distribute environments of uneven cost through a queue instead of static partitioning
- Pitfalls: A tacs_mutex lock on adding to the global residual -> contention grows with threads
- Pitfalls: Taking one element at a time means scheduling overhead can be large relative to element cost

```
if (assembler->numCompletedElements < total_size) {
  *index = assembler->numCompletedElements;
  assembler->numCompletedElements += 1;
}
// To avoid allocating memory inside the element loop ...
```

