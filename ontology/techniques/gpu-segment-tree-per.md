# Prioritized replay sum/min segment trees in CUDA: thread per query for queries and lower-bound search, per-level kernels for updates (`gpu-segment-tree-per`)

- Category: `data-pipeline`
- Bottleneck: `host-sync`, `pcie-transfer`
- Repositories: 1

Also known as: Prioritized-replay sum/min segment trees in CUDA - queries and lower-bound search with one thread per query, updates with a per-level kernel

## Cases

### [pytorch/rl](../../analyses/pytorch__rl.md)

- Evidence: [torchrl/csrc/cuda_segment_tree.cu · QueryKernel, ScanLowerBoundKernel, RecomputeTree (RecomputeLevelKernel per level), SetLeavesKernel](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/csrc/cuda_segment_tree.cu), [torchrl/csrc/segment_tree.h · CPU implementation](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/csrc/segment_tree.h)
- Use in training: Keep prioritized sampling on the GPU to remove CPU round trips for replay sampling and priority updates
- Pitfalls: SetLeavesKernel is a single-thread sequential loop (to guarantee duplicate-index order), and RecomputeTree recomputes the whole tree with log2(capacity) kernels regardless of update count - updating only the path is cheaper when updates are few (inferred)

```
int64_t index = 1;
while (index < capacity) {
  index <<= 1; T left_value = tree[index];
  if (current_value > left_value) { current_value -= left_value; index |= 1; }
}
out[i] = index ^ capacity;
```

