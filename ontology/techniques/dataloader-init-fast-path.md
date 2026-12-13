# Prebuild index caches on a shared path; fast_cache_load skips file existence checks and cross-rank barriers (`dataloader-init-fast-path`)

- Category: `preprocessing-reduction`
- Bottleneck: `host-sync`, `lock-contention`, `preprocessing-cost`
- Repositories: 1

Also known as: Pre-build index caches in a shared path, skip file-existence checks and inter-rank barriers with fast_cache_load, defer mmap to first access with defer_npy_index_mmap, build the initial cache multithreaded

## Cases

### [NVIDIA-NeMo/Megatron-Bridge](../../analyses/NVIDIA-NeMo__Megatron-Bridge.md)

- Evidence: [docs/performance-guide.md · Dataloader Initialization Performance (fast_cache_load, defer_npy_index_mmap, num_dataset_builder_threads)](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/2e5d458814049b7b4d9bbd20ec1ce5955d70dda8/docs/performance-guide.md)
- Use in training: Removes startup delay (minutes) of large data blends - suspect inter-rank barriers first.
- Pitfalls: All caches must already exist from a previous run.
- Pitfalls: Deferred mmap goes with num_workers>0 prefetch.

