# GPU 상태를 피클 없이 연속 공유 메모리 버퍼로 바이트 복사하고, 별도 런처(에이전트) 프로세스가 비동기 영속화 (`shm-checkpoint-async-persist`)

- 분류: `data-pipeline`
- 병목: `host-sync`, `postprocessing-cost`, `serialization`
- 사용 저장소: 1개

## 사례

### [intelligent-machine-learning/dlrover](../../analyses/intelligent-machine-learning__dlrover.md)

- 근거: [dlrover/trainer/torch/flash_checkpoint/engine.py · CheckpointEngine.save_state_dict_to_memory](https://github.com/intelligent-machine-learning/dlrover/blob/dbb84019b51b9dca0f8242123b49506efc80b84b/dlrover/trainer/torch/flash_checkpoint/engine.py), [dlrover/python/elastic_agent/torch/ckpt_saver.py · SharedMemoryHandler / AsyncCheckpointSaver](https://github.com/intelligent-machine-learning/dlrover/blob/dbb84019b51b9dca0f8242123b49506efc80b84b/dlrover/python/elastic_agent/torch/ckpt_saver.py), [docs/blogs/flash_checkpoint.md · Asynchronous Persistence](https://github.com/intelligent-machine-learning/dlrover/blob/dbb84019b51b9dca0f8242123b49506efc80b84b/docs/blogs/flash_checkpoint.md)
- 효과: claim: SSD 대비 10배, NAS 대비 약 100배, 65B 수천 GPU goodput 90%→95%; source: docs/blogs/flash_checkpoint.md; conditions: A100 PCIe4 32GB/s
- 학습에 쓰는 법: 메모리 저장을 자주(예 매 수십 스텝), 디스크 저장은 드물게 — 장애 시 날아가는 스텝 수를 줄인다.
- 함정: 첫 저장 때 상태 크기만큼 공유 메모리를 한 번에 잡음 — 호스트 RAM 이 GPU 상태 합 이상 필요
- 함정: 모든 랭크의 step 일치를 검사(verify_all_rank_step_consistent) 해야 섞인 체크포인트를 피함

```
if iter_num % save_memory_interval == 0:
    checkpointer.save_checkpoint(step, state_dict, ckpt_path, storage_type=StorageType.MEMORY)
if iter_num % save_storage_interval == 0:
    checkpointer.save_checkpoint(step, state_dict, ckpt_path, storage_type=StorageType.DISK)
```

