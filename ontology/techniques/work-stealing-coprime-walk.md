# Per-worker run queues; idle workers steal from other queues via random walks with coprime strides (owner PopFront single-thread optimized) (`work-stealing-coprime-walk`)

- Category: `cpu-parallel`
- Bottleneck: `load-imbalance`, `lock-contention`
- Repositories: 1

Also known as: Per-worker run queues + a worker with an empty queue steals from other queues in a random traversal with a coprime stride (single-thread optimization for the owner's PopFront)

## Cases

### [microsoft/onnxruntime](../../analyses/microsoft__onnxruntime.md)

- Evidence: [include/onnxruntime/core/platform/EigenNonBlockingThreadPool.h · ThreadPoolTempl::Steal / all_coprimes_](https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/include/onnxruntime/core/platform/EigenNonBlockingThreadPool.h)
- Use in training: Resolves load imbalance in CPU-environment rollouts with uneven episode lengths

```
// Coprimes are used for random walks over all threads in Steal
```

