# 체크포인트 가중치를 재사용 핀 메모리에 상주(제자리 unpin 지원) (`pinned-host-staging`)

- 분류: `data-pipeline`
- 병목: `dataloader-stall`, `gpu-idle`, `host-sync`, `pcie-transfer`, `preprocessing-cost`
- 사용 저장소: 5개

다른 이름: CPU 환경 관측·행동·보상 버퍼를 cudaHostAlloc 고정 메모리로 두고 비동기 복사 / DataLoader num_workers>0 + pin_memory=True로 입력 준비·전송을 학습과 겹치기 / cuda::make_pinned_buffer + 스트림별 비동기 복사로 H2D/D2H와 커널 겹치기 / 재사용 핀 메모리 풀(크기별 세트, cudaHostRegister)로 GPU→CPU 복사 / 체크포인트 가중치를 재사용 핀 메모리에 상주(제자리 unpin 지원)

## 사례

### [ByteDance-Seed/ByteCheckpoint](../../analyses/ByteDance-Seed__ByteCheckpoint.md)

- 근거: [bytecheckpoint/engine/memory_pool.py · PinnedMemoryPool._allocate / copy_gpu_tensor_to_cpu_pinned_mem_pool](https://github.com/ByteDance-Seed/ByteCheckpoint/blob/6f00167c153f3e65a67240aaa5ef4850a1c740fd/bytecheckpoint/engine/memory_pool.py)
- 학습에 쓰는 법: 매 체크포인트마다 핀 메모리를 새로 잡는 비용(수 초)을 없애고, 같은 형상 상태를 재사용 버퍼로 내린다.
- 함정: 참조가 0이 되기 전에 _deallocate 하면 같은 범위를 다시 등록해 cudaErrorHostMemoryAlreadyRegistered(712)
- 함정: 정확한 크기 일치만 재사용(더 큰 블록 재사용 안 함) — 단순하지만 단편화 가능

```
s = self._m[nbytes]
if not s:
    cpu_tensor = torch.empty([nbytes], dtype=torch.uint8).share_memory_()
    register(cpu_tensor.data_ptr(), cpu_tensor.numel()*cpu_tensor.element_size(), 0)
    s.add(untyped_storage(cpu_tensor))
return s.pop()
```

### [MoonshotAI/checkpoint-engine](../../analyses/MoonshotAI__checkpoint-engine.md)

- 근거: [checkpoint_engine/pin_memory.py · pin memory pool](https://github.com/MoonshotAI/checkpoint-engine/blob/0ac607299eb711cdd6b164e9eba04a7ade9cf98b/checkpoint_engine/pin_memory.py), [tests/test_reuse_pin_memory.py · reuse pin memory test](https://github.com/MoonshotAI/checkpoint-engine/blob/0ac607299eb711cdd6b164e9eba04a7ade9cf98b/tests/test_reuse_pin_memory.py)
- 학습에 쓰는 법: 매 갱신마다 핀 메모리를 다시 잡지 않는다.

### [NVIDIA/accelerated-computing-hub](../../analyses/NVIDIA__accelerated-computing-hub.md)

- 근거: [resources/blogs/modern_cuda_cpp_blogpost/code_steps/6_span_nvtx_cub_container_pinned_stream.cu · cuda::make_pinned_buffer / cuda::stream](https://github.com/NVIDIA/accelerated-computing-hub/blob/bb3d1dbc6bda28922afe3a4dfe56b75b23df7857/resources/blogs/modern_cuda_cpp_blogpost/code_steps/6_span_nvtx_cub_container_pinned_stream.cu), [tutorials/cuda-cpp/notebooks/02.03-Streams/Solutions/copy-overlap.cpp · copy-overlap](https://github.com/NVIDIA/accelerated-computing-hub/blob/bb3d1dbc6bda28922afe3a4dfe56b75b23df7857/tutorials/cuda-cpp/notebooks/02.03-Streams/Solutions/copy-overlap.cpp), [https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/ · 10.1 Data Transfer Between Host and Device (pinned memory, cudaMemcpyAsync, staged concurrent copy and execute)](https://github.com/NVIDIA/accelerated-computing-hub/blob/bb3d1dbc6bda28922afe3a4dfe56b75b23df7857/https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- 학습에 쓰는 법: 관측을 CPU 시뮬에서 GPU 정책으로 보낼 때 pinned 링 + 스트림
- 함정: Best Practices: pinned 메모리는 희소 자원, 과용 금지
- 함정: 기본 스트림 연산은 앞선 모든 작업을 기다림 — 비기본 스트림 사용

### [PufferAI/PufferLib](../../analyses/PufferAI__PufferLib.md)

- 근거: [src/pufferl.cu · cudaHostAlloc(&vec->observations, ..., cudaHostAllocPortable), cudaMemcpyAsync actions D2H](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/pufferl.cu)
- 학습에 쓰는 법: CPU 시뮬 → GPU 정책 경로에서 env 가 고정 메모리에 바로 쓰게 해 중간 복사·페이지 고정 비용 제거

```
cudaHostAlloc((void**)&vec->observations, obs_bytes, cudaHostAllocPortable);
cudaMemcpyAsync(&vec->actions[agent_start * NUM_ATNS], ..., cudaMemcpyDeviceToHost, stream);
```

### [stanford-cs336/assignment2-systems](../../analyses/stanford-cs336__assignment2-systems.md)

- 근거: [https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html · Enable asynchronous data loading and augmentation](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html), [https://huggingface.co/docs/transformers/main/en/perf_train_gpu_one · Data preloading: dataloader_pin_memory / dataloader_num_workers](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/https://huggingface.co/docs/transformers/main/en/perf_train_gpu_one)
- 학습에 쓰는 법: 오프라인 RL·모방 학습 데이터 적재를 GPU 계산 뒤로 숨긴다
- 함정: 기본 num_workers=0(동기 적재)

