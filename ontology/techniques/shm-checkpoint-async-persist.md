# Byte-copy GPU state into a contiguous shared-memory buffer without pickling; a separate launcher (agent) process persists asynchronously (`shm-checkpoint-async-persist`)

- Category: `data-pipeline`
- Bottleneck: `host-sync`, `postprocessing-cost`, `serialization`
- Repositories: 1

Also known as: Byte-copy GPU state without pickle into a contiguous shared memory buffer; a separate launcher (agent) process persists asynchronously

## Cases

### [intelligent-machine-learning/dlrover](../../analyses/intelligent-machine-learning__dlrover.md)

- Evidence: [dlrover/trainer/torch/flash_checkpoint/engine.py · CheckpointEngine.save_state_dict_to_memory](https://github.com/intelligent-machine-learning/dlrover/blob/dbb84019b51b9dca0f8242123b49506efc80b84b/dlrover/trainer/torch/flash_checkpoint/engine.py), [dlrover/python/elastic_agent/torch/ckpt_saver.py · SharedMemoryHandler / AsyncCheckpointSaver](https://github.com/intelligent-machine-learning/dlrover/blob/dbb84019b51b9dca0f8242123b49506efc80b84b/dlrover/python/elastic_agent/torch/ckpt_saver.py), [docs/blogs/flash_checkpoint.md · Asynchronous Persistence](https://github.com/intelligent-machine-learning/dlrover/blob/dbb84019b51b9dca0f8242123b49506efc80b84b/docs/blogs/flash_checkpoint.md)
- Effect: claim: 10x vs SSD, ~100x vs NAS, goodput 90%→95% for 65B on thousands of GPUs; source: docs/blogs/flash_checkpoint.md; conditions: A100 PCIe4 32GB/s
- Use in training: Save to memory often (e.g. every few dozen steps), to disk rarely — reduces steps lost on failure.
- Pitfalls: First save allocates shared memory for the full state size at once — host RAM must exceed total GPU state
- Pitfalls: Must verify step consistency across all ranks (verify_all_rank_step_consistent) to avoid mixed checkpoints

```
if iter_num % save_memory_interval == 0:
    checkpointer.save_checkpoint(step, state_dict, ckpt_path, storage_type=StorageType.MEMORY)
if iter_num % save_storage_interval == 0:
    checkpointer.save_checkpoint(step, state_dict, ckpt_path, storage_type=StorageType.DISK)
```

