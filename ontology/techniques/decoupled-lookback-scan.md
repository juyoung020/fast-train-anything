# Single-pass scan: each tile publishes status (INVALID/PARTIAL/INCLUSIVE) and resolves its prefix by sliding a 32-predecessor warp window backward (`decoupled-lookback-scan`)

- Category: `thread-sync-reduction`
- Bottleneck: `host-sync`, `lock-contention`, `memory-bandwidth`
- Repositories: 1

Also known as: Single-pass scan - each tile publishes a state (INVALID/PARTIAL/INCLUSIVE) and a window of 32 predecessor tiles per warp slides backward to finalize the prefix sum

## Cases

### [NVIDIA/cccl](../../analyses/NVIDIA__cccl.md)

- Evidence: [cub/cub/agent/single_pass_scan_operators.cuh · TilePrefixCallbackOp::operator() / ProcessWindow](https://github.com/NVIDIA/cccl/blob/4733e10ff67bb1aaeba9d76646ec21b5cf2a9946/cub/cub/agent/single_pass_scan_operators.cuh)
- Use in training: Accumulation like GAE and returns, and variable-length stream compaction, in 1 pass instead of 2 - reads n and writes n bytes, near memcpy speed
- Pitfalls: Assumes block execution order, so tile indices must be assigned dynamically with an atomic at block start to avoid deadlock
- Pitfalls: State and value must be packed in one word (when possible) to avoid memory-ordering problems

```
int predecessor_idx = tile_idx - threadIdx.x - 1;          // each warp lane looks at one predecessor tile
ProcessWindow(predecessor_idx, predecessor_status, window_aggregate, construct_delay());
exclusive_prefix = window_aggregate;
while (::__all_sync(0xffffffff, (predecessor_status != StatusWord(SCAN_TILE_INCLUSIVE)))) {
  predecessor_idx -= detail::warp_threads;
  ProcessWindow(...);  exclusive_prefix = scan_op(window_aggregate, exclusive_prefix);
}
```

