# 최고 모델 체크포인트를 크기 1 큐 데몬 스레드로 비동기 저장 (`async-checkpoint-writer`)

- 분류: `postprocessing-reduction`
- 병목: `gpu-idle`, `host-sync`, `memory-capacity`, `postprocessing-cost`, `serialization`
- 사용 저장소: 10개

다른 이름: 3FS 일괄 쓰기 API로 대규모 병렬 체크포인트(Fire-Flyer 논문 노드당 10 GiB/s 이상, 약 5분 주기) / D2H 후 파일 쓰기는 Future 로 비동기, 학습은 즉시 재개 / 비동기 읽기/쓰기 + cache_pool·data_copy_concurrency 컨텍스트로 동시성 제한 / 스레드풀 비동기 체크포인트 기록 + max_concurrent_gb로 동시 기록 샤드 용량 제한(호스트 메모리 폭주 방지), wait_until_finished로만 대기 / 요약(summary)을 백그라운드 스레드에서 쓰고 step 경계에서만 block_until_ready / 저장 호출은 호스트 복사 후 즉시 반환, 커밋 future 는 백그라운드 스레드가 기다리고 장벽·원자적 이름 변경으로 완료 / 체크포인트를 D2H 스테이징 → 저장소 쓰기 파이프라인으로 나누고 메모리 예산 안에서 겹쳐 실행, 학습은 스테이징 후 즉시 재개 / 체크포인트를 고정 CPU 메모리로 스테이징한 뒤 백그라운드에서 저장(학습 비차단) / 체크포인트를 별도 프로세스 그룹으로 비동기 저장(Future), 다음 저장 전에만 이전 Future 대기 / 최고 모델 체크포인트를 크기 1 큐 데몬 스레드로 비동기 저장

## 사례

### [ByteDance-Seed/ByteCheckpoint](../../analyses/ByteDance-Seed__ByteCheckpoint.md)

- 근거: [bytecheckpoint/engine/store_engine.py · store_model_optim_state(async_io=True)](https://github.com/ByteDance-Seed/ByteCheckpoint/blob/6f00167c153f3e65a67240aaa5ef4850a1c740fd/bytecheckpoint/engine/store_engine.py)
- 효과: claim: 학습 정지 시간 평균 54.20배 감소; source: https://arxiv.org/abs/2407.20143; conditions: 논문 비교
- 학습에 쓰는 법: 체크포인트 비용을 GPU 단계에서 D2H 복사만으로 줄인다.
- 함정: 다음 저장 전에 이전 Future 완료 확인 필요 — 핀 버퍼를 덮어쓰면 손상

### [TensorAeroSpace/TensorAeroSpace](../../analyses/TensorAeroSpace__TensorAeroSpace.md)

- 근거: [tensoraerospace/agent/ppo/model.py · _AsyncBestCheckpointSaver](https://github.com/TensorAeroSpace/TensorAeroSpace/blob/c4def9bda8035ec6996ed1a92bf63e14f0f4954e/tensoraerospace/agent/ppo/model.py), [tensoraerospace/agent/ppo/model.py · _atomic_torch_save](https://github.com/TensorAeroSpace/TensorAeroSpace/blob/c4def9bda8035ec6996ed1a92bf63e14f0f4954e/tensoraerospace/agent/ppo/model.py)
- 학습에 쓰는 법: 평가마다 best 체크포인트를 쓰는 학습 루프에서 디스크 쓰기로 GPU 가 멈추지 않게 한다.
- 함정: state_dict 를 CPU 로 떼어(_state_dict_cpu) 넘겨야 학습이 가중치를 덮어쓰는 경쟁이 없다
- 함정: tmp 파일에 쓰고 os.replace 로 원자적 교체
- 함정: best 는 단조라 대기 중인 이전 작업을 버려도 안전하다는 전제

```
self._q = queue.Queue(maxsize=1)
try:
    self._q.put_nowait(job)
except queue.Full:
    _ = self._q.get_nowait()   # 오래된 best 는 버림
    self._q.put_nowait(job)
```

### [allenai/OLMo-core](../../analyses/allenai__OLMo-core.md)

- 근거: [src/olmo_core/train/callbacks/checkpointer.py · CheckpointerCallback (save_async, _await_last_checkpoint, dist.new_group)](https://github.com/allenai/OLMo-core/blob/2510b6347c09f4ee93790427deb6aeadf22566c8/src/olmo_core/train/callbacks/checkpointer.py), [src/olmo_core/distributed/checkpoint/__init__.py · async_save_state_dict](https://github.com/allenai/OLMo-core/blob/2510b6347c09f4ee93790427deb6aeadf22566c8/src/olmo_core/distributed/checkpoint/__init__.py)
- 학습에 쓰는 법: 긴 학습의 저장 정지를 학습과 겹친다.
- 함정: 저장 중 메모리 사본이 필요 — 메모리 여유 확인.
- 함정: 마지막 체크포인트는 save_async=False로 동기 저장.

```
if save_async:
    path, self._future = self.trainer.save_checkpoint_async(ephemeral=ephemeral)
...
self.checkpointer.process_group = dist.new_group(timeout=timedelta(minutes=30))
```

### [apple/axlearn](../../analyses/apple__axlearn.md)

- 근거: [axlearn/common/checkpointer.py · async_save_tf_savables / max_concurrent_gb / max_concurrent_restore_gb](https://github.com/apple/axlearn/blob/34aed43c1b6e581c4753d06d7cbeedd5010ef26b/axlearn/common/checkpointer.py)
- 학습에 쓰는 법: 비동기 저장은 동시 용량 상한과 함께.

### [areal-project/AReaL](../../analyses/areal-project__AReaL.md)

- 근거: [areal/utils/async_checkpoint.py · AsyncCheckpointManager](https://github.com/areal-project/AReaL/blob/792554ffe7a50fbcde5c66ab843eeb46737fffd2/areal/utils/async_checkpoint.py)
- 학습에 쓰는 법: 주기적 체크포인트 저장 중 학습 GPU 가 디스크 쓰기를 기다리지 않게 한다
- 함정: 랭크 샤드 크기만큼 고정 메모리 추가
- 함정: 백그라운드 스레드 장벽은 메인 스레드와 다른 프로세스 그룹을 써야 교착 없음
- 함정: 이전 저장이 끝나기 전에 다음 저장을 시작하지 않음(_bg_future 확인)

```
- ASYNC: process-based async with pinned memory staging,
  extra CPU pinned memory proportional to per-rank model shard size
self._executor = ThreadPoolExecutor(max_workers=1)
# _pg: used by dcp.async_save on the main thread.
# _consolidation_pg: used by consolidation barriers on the bg thread.
```

### [deepseek-ai/3FS](../../analyses/deepseek-ai__3FS.md)

- 근거: [README.md · Checkpointing](https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/README.md), [https://arxiv.org/abs/2408.14158 · Checkpointing](https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/https://arxiv.org/abs/2408.14158)
- 효과: claim: 노드당 10 GiB/s 이상, 저장 수 초, 5분 주기; source: https://arxiv.org/abs/2408.14158; conditions: Fire-Flyer 2
- 학습에 쓰는 법: 체크포인트를 자주(분 단위) 저장해 장애 손실을 줄인다.

### [google-research/t5x](../../analyses/google-research__t5x.md)

- 근거: [t5x/trainer.py · write_summaries background thread](https://github.com/google-research/t5x/blob/2045b332cf19887885a74ef1bd6b2adb2a7ca634/t5x/trainer.py)
- 학습에 쓰는 법: 로그 쓰기가 학습 스텝을 막지 않게

### [google/orbax](../../analyses/google__orbax.md)

- 근거: [checkpoint/orbax/checkpoint/v0/_src/checkpointers/async_checkpointer.py · _background_wait_for_commit_futures / _on_commit_callback](https://github.com/google/orbax/blob/08d5f342b44e6d1f874a81ad51d34ee349633da4/checkpoint/orbax/checkpoint/v0/_src/checkpointers/async_checkpointer.py)
- 학습에 쓰는 법: JAX/Flax RL 학습에서 체크포인트를 학습 스텝과 겹친다
- 함정: 다음 저장 전에 이전 커밋이 끝나야 함(동시 두 개 금지), 완료 전 프로세스 종료 시 미완 체크포인트는 원자적 커밋 덕에 무시됨

```
"""A function to be run in a background thread that waits for futures."""
future.ChainedFuture(commit_futures, cb=lambda: None).result(...)
commit_duration_secs = time.time() - thread_start_time
```

### [google/tensorstore](../../analyses/google__tensorstore.md)

- 근거: [docs/context.rst · Context.cache_pool, data_copy_concurrency](https://github.com/google/tensorstore/blob/7b7b6b1d427907b854a6d16158caa41a3d9a83e8/docs/context.rst), [tensorstore/internal/cache/async_cache.h · AsyncCache](https://github.com/google/tensorstore/blob/7b7b6b1d427907b854a6d16158caa41a3d9a83e8/tensorstore/internal/cache/async_cache.h)
- 학습에 쓰는 법: 체크포인트 I/O 를 학습과 겹침

### [meta-pytorch/torchsnapshot](../../analyses/meta-pytorch__torchsnapshot.md)

- 근거: [torchsnapshot/scheduler.py · _WritePipeline.stage_buffer / write_buffer, get_process_memory_budget_bytes](https://github.com/meta-pytorch/torchsnapshot/blob/271ba4ee23217ad3a9a3afb67aca073ee2eba26c/torchsnapshot/scheduler.py), [README.md · overlapped device-to-host copy and storage I/O](https://github.com/meta-pytorch/torchsnapshot/blob/271ba4ee23217ad3a9a3afb67aca073ee2eba26c/README.md)
- 학습에 쓰는 법: 학습 루프의 체크포인트는 GPU→CPU 복사만 동기로 하고 디스크 쓰기는 백그라운드로
- 함정: 스테이징 비용(get_staging_cost_bytes)을 예산에서 빼며 진행 — 예산이 작으면 직렬화돼 느려짐

```
available_mem_bytes = int(psutil.virtual_memory().available * _AVAILABLE_MEMORY_MULTIPLIER)
local_world_size = get_local_world_size(pg)
memory_budget_bytes = min(available_mem_bytes // local_world_size, _MAX_PER_RANK_MEMORY_BUDGET_BYTES)
```

