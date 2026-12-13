# Auto par_iter batch size from items/threads, with min/max bounds and batches per thread (`batching-strategy-par-iter`)

- Category: `scheduling-batching`
- Bottleneck: `launch-overhead`, `load-imbalance`
- Repositories: 1

Also known as: par_iter batch size auto-set to items/threads, with min/max bounds and batches-per-thread tuning

## Cases

### [bevyengine/bevy](../../analyses/bevyengine__bevy.md)

- Evidence: [crates/bevy_ecs/src/batching.rs · BatchingStrategy](https://github.com/bevyengine/bevy/blob/3818d2003a0f3f1ac4b7ed188a60995cbccfcfcc/crates/bevy_ecs/src/batching.rs)
- Use in training: In CPU-parallel entity updates, size work units between scheduling overhead and load balance.
- Pitfalls: Assumes uniform per-item work - if uneven, raise batches_per_thread for load balancing

```
/// By default, this batch size is automatically determined by dividing the
/// number of items to process by the number of threads (rounded up).
pub batches_per_thread: usize,
```

