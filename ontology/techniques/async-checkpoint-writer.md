# Thread-pool async checkpoint writes + max_concurrent_gb cap on concurrently written shards (prevents host memory blowup) (`async-checkpoint-writer`)

- Category: `postprocessing-reduction`
- Bottleneck: `gpu-idle`, `host-sync`, `memory-capacity`, `postprocessing-cost`, `serialization`
- Repositories: 10

Also known as: After D2H, file writes are async via Future and training resumes immediately / Async read/write + concurrency limits via cache_pool and data_copy_concurrency contexts / Massively parallel checkpointing via 3FS batched write API (Fire-Flyer paper - 10+ GiB/s per node, ~5-minute interval) / Save call returns right after host copy; a background thread waits on the commit future, finishing with a barrier and atomic rename / Save checkpoints asynchronously via a separate process group (Future), waiting on the previous Future only before the next save / Save the best-model checkpoint asynchronously with a size-1 queue daemon thread / Split a checkpoint into a D2H staging -> storage write pipeline and run them overlapped within a memory budget, with training resuming right after staging / Stage checkpoints into pinned CPU memory, then save in the background (non-blocking for training) / Thread-pool async checkpoint writes + max_concurrent_gb capping concurrently written shard volume (prevents host memory blowup), wait only via wait_until_finished / Write summaries on a background thread, block_until_ready only at step boundaries

## Cases

### [ByteDance-Seed/ByteCheckpoint](../../analyses/ByteDance-Seed__ByteCheckpoint.md)

- Evidence: [bytecheckpoint/engine/store_engine.py · store_model_optim_state(async_io=True)](https://github.com/ByteDance-Seed/ByteCheckpoint/blob/6f00167c153f3e65a67240aaa5ef4850a1c740fd/bytecheckpoint/engine/store_engine.py)
- Effect: claim: Average 54.20x reduction in training stall time; source: https://arxiv.org/abs/2407.20143; conditions: paper comparison
- Use in training: Reduce checkpoint cost on the GPU side to just the D2H copy.
- Pitfalls: Must confirm the previous Future completed before the next save - overwriting pinned buffers corrupts data

### [TensorAeroSpace/TensorAeroSpace](../../analyses/TensorAeroSpace__TensorAeroSpace.md)

- Evidence: [tensoraerospace/agent/ppo/model.py · _AsyncBestCheckpointSaver](https://github.com/TensorAeroSpace/TensorAeroSpace/blob/c4def9bda8035ec6996ed1a92bf63e14f0f4954e/tensoraerospace/agent/ppo/model.py), [tensoraerospace/agent/ppo/model.py · _atomic_torch_save](https://github.com/TensorAeroSpace/TensorAeroSpace/blob/c4def9bda8035ec6996ed1a92bf63e14f0f4954e/tensoraerospace/agent/ppo/model.py)
- Use in training: In training loops that write the best checkpoint at every evaluation, keep disk writes from stalling the GPU.
- Pitfalls: state_dict must be detached to CPU (_state_dict_cpu) before handing off so training does not race to overwrite the weights
- Pitfalls: Write to a tmp file and swap atomically with os.replace
- Pitfalls: Assumes best is monotonic, so dropping a pending earlier job is safe

```
self._q = queue.Queue(maxsize=1)
try:
    self._q.put_nowait(job)
except queue.Full:
    _ = self._q.get_nowait()   # discard the stale best
    self._q.put_nowait(job)
```

### [allenai/OLMo-core](../../analyses/allenai__OLMo-core.md)

- Evidence: [src/olmo_core/train/callbacks/checkpointer.py · CheckpointerCallback (save_async, _await_last_checkpoint, dist.new_group)](https://github.com/allenai/OLMo-core/blob/2510b6347c09f4ee93790427deb6aeadf22566c8/src/olmo_core/train/callbacks/checkpointer.py), [src/olmo_core/distributed/checkpoint/__init__.py · async_save_state_dict](https://github.com/allenai/OLMo-core/blob/2510b6347c09f4ee93790427deb6aeadf22566c8/src/olmo_core/distributed/checkpoint/__init__.py)
- Use in training: Overlap checkpoint-save stalls of long training runs with training.
- Pitfalls: Needs an in-memory copy during save; check memory headroom.
- Pitfalls: Final checkpoint saved synchronously with save_async=False.

```
if save_async:
    path, self._future = self.trainer.save_checkpoint_async(ephemeral=ephemeral)
...
self.checkpointer.process_group = dist.new_group(timeout=timedelta(minutes=30))
```

### [apple/axlearn](../../analyses/apple__axlearn.md)

- Evidence: [axlearn/common/checkpointer.py · async_save_tf_savables / max_concurrent_gb / max_concurrent_restore_gb](https://github.com/apple/axlearn/blob/34aed43c1b6e581c4753d06d7cbeedd5010ef26b/axlearn/common/checkpointer.py)
- Use in training: Pair async saving with a concurrent-volume cap.

### [areal-project/AReaL](../../analyses/areal-project__AReaL.md)

- Evidence: [areal/utils/async_checkpoint.py · AsyncCheckpointManager](https://github.com/areal-project/AReaL/blob/792554ffe7a50fbcde5c66ab843eeb46737fffd2/areal/utils/async_checkpoint.py)
- Use in training: Keep training GPUs from waiting on disk writes during periodic checkpoint saves
- Pitfalls: Extra pinned memory equal to the rank shard size
- Pitfalls: Background thread barriers must use a process group different from the main thread to avoid deadlock
- Pitfalls: Do not start the next save before the previous one finishes (check _bg_future)

```
- ASYNC: process-based async with pinned memory staging,
  extra CPU pinned memory proportional to per-rank model shard size
self._executor = ThreadPoolExecutor(max_workers=1)
# _pg: used by dcp.async_save on the main thread.
# _consolidation_pg: used by consolidation barriers on the bg thread.
```

### [deepseek-ai/3FS](../../analyses/deepseek-ai__3FS.md)

- Evidence: [README.md · Checkpointing](https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/README.md), [https://arxiv.org/abs/2408.14158 · Checkpointing](https://arxiv.org/abs/2408.14158)
- Effect: claim: 10+ GiB/s per node, saves in seconds, 5-minute interval; source: https://arxiv.org/abs/2408.14158; conditions: Fire-Flyer 2
- Use in training: Checkpoint frequently (minute scale) to reduce failure losses.

### [google-research/t5x](../../analyses/google-research__t5x.md)

- Evidence: [t5x/trainer.py · write_summaries background thread](https://github.com/google-research/t5x/blob/2045b332cf19887885a74ef1bd6b2adb2a7ca634/t5x/trainer.py)
- Use in training: Log writes do not block training steps

### [google/orbax](../../analyses/google__orbax.md)

- Evidence: [checkpoint/orbax/checkpoint/v0/_src/checkpointers/async_checkpointer.py · _background_wait_for_commit_futures / _on_commit_callback](https://github.com/google/orbax/blob/08d5f342b44e6d1f874a81ad51d34ee349633da4/checkpoint/orbax/checkpoint/v0/_src/checkpointers/async_checkpointer.py)
- Use in training: Overlap checkpoints with training steps in JAX/Flax RL training
- Pitfalls: The previous commit must finish before the next save (no two concurrent); if the process exits before completion, the incomplete checkpoint is ignored thanks to atomic commit

```
"""A function to be run in a background thread that waits for futures."""
future.ChainedFuture(commit_futures, cb=lambda: None).result(...)
commit_duration_secs = time.time() - thread_start_time
```

### [google/tensorstore](../../analyses/google__tensorstore.md)

- Evidence: [docs/context.rst · Context.cache_pool, data_copy_concurrency](https://github.com/google/tensorstore/blob/7b7b6b1d427907b854a6d16158caa41a3d9a83e8/docs/context.rst), [tensorstore/internal/cache/async_cache.h · AsyncCache](https://github.com/google/tensorstore/blob/7b7b6b1d427907b854a6d16158caa41a3d9a83e8/tensorstore/internal/cache/async_cache.h)
- Use in training: Overlap checkpoint I/O with training

### [meta-pytorch/torchsnapshot](../../analyses/meta-pytorch__torchsnapshot.md)

- Evidence: [torchsnapshot/scheduler.py · _WritePipeline.stage_buffer / write_buffer, get_process_memory_budget_bytes](https://github.com/meta-pytorch/torchsnapshot/blob/271ba4ee23217ad3a9a3afb67aca073ee2eba26c/torchsnapshot/scheduler.py), [README.md · overlapped device-to-host copy and storage I/O](https://github.com/meta-pytorch/torchsnapshot/blob/271ba4ee23217ad3a9a3afb67aca073ee2eba26c/README.md)
- Use in training: In a training loop's checkpoint, do only the GPU->CPU copy synchronously and do disk writes in the background
- Pitfalls: Proceeds while subtracting the staging cost (get_staging_cost_bytes) from the budget - a small budget serializes and slows it

```
available_mem_bytes = int(psutil.virtual_memory().available * _AVAILABLE_MEMORY_MULTIPLIER)
local_world_size = get_local_world_size(pg)
memory_budget_bytes = min(available_mem_bytes // local_world_size, _MAX_PER_RANK_MEMORY_BUDGET_BYTES)
```

