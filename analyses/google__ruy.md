# google/ruy

## Overview
TFLite's default CPU GEMM. Aimed at small/medium matrices and int8. The highlight is the design that minimizes thread synchronization.

## Techniques
### Atomic counter + pre-reservation (`dynamic-work-queue-threads`): `ruy/trmul.cc`
```cpp
int block_id = thread_id_;
while (block_id < num_blocks) {
  const int next_block_id = atomic_block_id_->fetch_add(1, std::memory_order_relaxed);
  EnsurePacked(...); params_->RunKernel(...);
  block_id = next_block_id;
}
```
The next block is reserved before computing, so atomic-operation latency is hidden behind computation. No locks.

### Cooperative lazy packing (`lazy-cooperative-packing`)
For each block, the thread that changes the packing state to kInProgress with CAS does the packing. The "packing phase → barrier → compute" structure disappears. Weak CAS fails spuriously often because of false sharing at the 64B reservation unit, so strong is used. Thread-local flags skip most atomic operations.

### Fractal block traversal (`fractal-block-traversal`): `ruy/block_map.cc`: exceeding the local cache → Z/U, exceeding the LLC → Hilbert.
### 1-bit tuning (`microarch-tuned-kernel-variants`): `ruy/tune.h`.
### Prepacking cache (`offline-weight-repack`): `ruy/prepacked_cache.h`.

## Use in training
- Worker task distribution: mutex queue → atomic counter + pre-reservation.
- Replace barriers between phases with "the first thread to arrive prepares when needed".
- A weight-packing cache for LSTM policy rollouts.

## Sources
- https://github.com/google/ruy/blob/922de128296c181e812eba5a1038898e04b51253/ruy/trmul.cc
- https://github.com/google/ruy/blob/922de128296c181e812eba5a1038898e04b51253/ruy/block_map.cc
- https://github.com/google/ruy/blob/922de128296c181e812eba5a1038898e04b51253/ruy/tune.h
