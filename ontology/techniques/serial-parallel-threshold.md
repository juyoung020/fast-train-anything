# Loop serially below an entity-count threshold or with one thread (`serial-parallel-threshold`)

- Category: `thread-sync-reduction`
- Bottleneck: `launch-overhead`, `thread-oversubscription`
- Repositories: 1

Also known as: Serial iteration when entity count is below a threshold or only one thread

## Cases

### [avianphysics/avian](../../analyses/avianphysics__avian.md)

- Evidence: [src/utils.rs · ParallelQueryForEach::par_for_each (task_pool.thread_num() > 1 && self.count() >= min_parallel_len)](https://github.com/avianphysics/avian/blob/85e38751db4028363d02c683a8905da41f4edbaf/src/utils.rs)
- Use in training: Don't push small batches or light phases to the thread pool; branch to serial by size
- Pitfalls: Threshold measured on lightweight work like position integration (comment); can be lower for heavier work

