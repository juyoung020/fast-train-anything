# 워커와 부모가 공유 메모리 TensorDict 버퍼를 공유하고 파이프로는 명령만 (`shared-memory-index-passing`)

- 분류: `data-pipeline`
- 병목: `memory-roundtrip`, `serialization`
- 사용 저장소: 2개

다른 이름: 궤적 텐서를 공유 메모리에 미리 할당하고 프로세스 간에는 버퍼 인덱스(slice)만 전달 / 워커와 부모가 공유 메모리 TensorDict 버퍼를 공유하고 파이프로는 명령만

## 사례

### [alex-petrenko/sample-factory](../../analyses/alex-petrenko__sample-factory.md)

- 근거: [sample_factory/algo/utils/shared_buffers.py · init_tensor (share_memory_), BufferMgr.__init__ (traj_buffer_queues.put(slice(...)))](https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/utils/shared_buffers.py)
- 학습에 쓰는 법: 다중 프로세스 수집에서 관측을 pickle 로 보내지 말고 공유 텐서 + 인덱스 큐로 바꾼다
- 함정: 초기값을 MAGIC_FLOAT/MAGIC_INT 로 채워 초기화 안 된 데이터 사용을 눈에 띄게 함(디버깅 요령)
- 함정: async 모드는 샘플용·학습용 두 벌(×2) 필요

```
t = t.to(device)
# CUDA tensors are already shared by default
if share and not t.is_cuda:
    t.share_memory_()
self.traj_buffer_queues[device].put(slice(i, i + self.sampling_trajectories_per_iteration))
```

### [pytorch/rl](../../analyses/pytorch__rl.md)

- 근거: [torchrl/envs/batched_envs.py · _run_worker_pipe_shared_mem, shared_memory=True (기본), non_blocking 장치 이동](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/envs/batched_envs.py)
- 학습에 쓰는 법: 관측 pickle 대신 공유 텐서 버퍼에 쓰기
- 함정: 워커가 메타데이터를 보고하는 경우 처음엔 파이프로 시작해 버퍼 할당 후 전환

```
if self._use_buffers and not self._metadata_from_workers:
    func = _run_worker_pipe_shared_mem
```

