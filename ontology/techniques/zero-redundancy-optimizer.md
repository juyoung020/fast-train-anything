# 층마다 fully_shard, 마지막 층만 reshard_after_forward=False (`zero-redundancy-optimizer`)

- 분류: `parallelism-data`
- 병목: `communication`, `compute-bound`, `memory-capacity`, `optimizer-state-memory`
- 사용 저장소: 13개

다른 이름: Adam+순수 DP 최대 모델 = HBM/10 파라미터 규칙과 FSDP(ZeRO-3) 비용 / DDP Shampoo ZeRO-1 — 전처리 상태·계산을 num_trainers_per_group 안에서 분산 / DeepSpeed ZeRO 통합 + Megatron TP/PP 3D 병렬 / FSDP(가중치 샤딩, all-gather로 펼쳐 계산, reduce-scatter로 기울기) + 샤딩 옵티마이저 상태(ZeRO-1) / FSDP2(fully_shard, DTensor 샤드) 블록 단위 래핑 + MixedPrecisionPolicy(param bf16, reduce fp32) + 마지막 층은 정방향 뒤 재샤딩 안 함 / LowLevelZero(ZeRO-1/2)·Gemini(ZeRO-3+오프로드)·TorchFSDP 플러그인 / ZeRO 1/2/3 — 옵티마이저 상태 → +기울기 → +파라미터를 DP 랭크별로 샤딩, 연속 기울기 버퍼·IPG 버킷 reduce / ZeRO-1 — 기울기 ReduceScatter(ncclAvg)로 옵티마이저 상태·마스터를 랭크별 샤드 / ZeRO-1 — 옵티마이저 상태를 DP 랭크로 샤드(optim/zero.py) / 분산 옵티마이저 — 기울기 버퍼를 DP 랭크별 샤드로 reduce-scatter, FP32 마스터·Adam 상태는 샤드만, 갱신 후 파라미터 all-gather(다음 정방향과 겹침 가능) / 옵티마이저 상태 ZeRO-3 샤딩, 멀티 포드는 DCN 으로 데이터 복제 리덕션 / 옵티마이저 상태를 rank 간 분할(ZeroRedundancyOptimizer) / 층마다 fully_shard, 마지막 층만 reshard_after_forward=False

## 사례

### [EleutherAI/gpt-neox](../../analyses/EleutherAI__gpt-neox.md)

- 근거: [configs/ · zero_optimization 설정](https://github.com/EleutherAI/gpt-neox/blob/4b7d32bb7f6b96ce3ff6014b83a174a4448043d4/configs/)
- 학습에 쓰는 법: 설정 파일로 병렬 조합 선택.

### [NVIDIA/Megatron-LM](../../analyses/NVIDIA__Megatron-LM.md)

- 근거: [megatron/core/optimizer/distrib_optimizer.py · DistributedOptimizer](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/optimizer/distrib_optimizer.py), [megatron/core/distributed/param_and_grad_buffer.py · start_param_sync (overlap_param_gather)](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/distributed/param_and_grad_buffer.py)
- 학습에 쓰는 법: Adam 상태 메모리를 DP 수로 나눈다.
- 함정: 체크포인트는 DP 크기가 바뀌어도 읽히도록 reshardable 형식 필요.

### [deepspeedai/DeepSpeed](../../analyses/deepspeedai__DeepSpeed.md)

- 근거: [deepspeed/runtime/zero/stage_1_and_2.py · DeepSpeedZeroOptimizer (contiguous_gradients, reduce_bucket_size=500000000, overlap_comm)](https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/deepspeed/runtime/zero/stage_1_and_2.py), [deepspeed/runtime/zero/stage3.py · DeepSpeedZeroOptimizer_Stage3](https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/deepspeed/runtime/zero/stage3.py)
- 학습에 쓰는 법: 단일 노드 다중 GPU에서 큰 모델 Adam 메모리를 GPU 수로 나눔.
- 함정: overlap_comm 기본 False — 켜야 역전파와 reduce가 겹친다.
- 함정: 버킷 500M 원소 기본값은 메모리 여유 없으면 줄여야.

### [facebookresearch/lingua](../../analyses/facebookresearch__lingua.md)

- 근거: [lingua/distributed.py · default_fsdp_grouping_plan](https://github.com/facebookresearch/lingua/blob/437d680e521873bb5971067148a69587790da853/lingua/distributed.py)
- 학습에 쓰는 법: 마지막 층은 역전파 첫 단계에서 바로 다시 쓰므로 다시 모으지 않는다.

### [facebookresearch/optimizers](../../analyses/facebookresearch__optimizers.md)

- 근거: [distributed_shampoo/distributor/shampoo_ddp_distributor.py · DDPDistributor](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/distributor/shampoo_ddp_distributor.py)
- 학습에 쓰는 법: 옵티마이저 메모리를 그룹 크기로 나눈다.
- 함정: num_trainers_per_group 은 품질 무관, 통신/계산 교환 — 8·16·32·64 탐색

### [hpcaitech/ColossalAI](../../analyses/hpcaitech__ColossalAI.md)

- 근거: [colossalai/booster/plugin/low_level_zero_plugin.py · LowLevelZeroPlugin](https://github.com/hpcaitech/ColossalAI/blob/5c50b03a0f770adb0accb193d1e44ba3f82bd0b4/colossalai/booster/plugin/low_level_zero_plugin.py), [colossalai/booster/plugin/gemini_plugin.py · GeminiPlugin](https://github.com/hpcaitech/ColossalAI/blob/5c50b03a0f770adb0accb193d1e44ba3f82bd0b4/colossalai/booster/plugin/gemini_plugin.py)
- 학습에 쓰는 법: 플러그인 교체로 병렬 전략 비교.

### [huggingface/nanotron](../../analyses/huggingface__nanotron.md)

- 근거: [src/nanotron/optim/zero.py · ZeroDistributedOptimizer](https://github.com/huggingface/nanotron/blob/a1d47c7ef0f2442a25871e9d5aa4105313d1c37a/src/nanotron/optim/zero.py)
- 학습에 쓰는 법: Adam 메모리 절약.

### [jax-ml/scaling-book](../../analyses/jax-ml__scaling-book.md)

- 근거: [training.md · num_params = HBM per device / 10](https://github.com/jax-ml/scaling-book/blob/173fb0851d7e654872f0327aff2e17607cf24106/training.md)
- 학습에 쓰는 법: 모델·옵티마이저 상태가 GPU 메모리에 들어가는지 먼저 계산
- 함정: 활성 메모리·체크포인트 제외한 하한

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- 근거: [llmc/zero.cuh · multi_gpu_async_reduce_gradient / set_zero_configs](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/zero.cuh)
- 학습에 쓰는 법: 데이터 병렬에서 Adam m·v를 랭크 수만큼 나눠 메모리 절약.
- 함정: ncclGroupStart/End 로 여러 텐서 통신을 NCCL 커널 하나로 묶는다.

```
cudaCheck(cudaStreamWaitEvent(config->nccl_stream, config->compute_nccl_sync));
ncclCheck(ncclGroupStart()); // aggregate all pointers in a single NCCL GPU kernel.
... ncclReduceScatter(..., ncclFloatX, ncclAvg, config->nccl_comm, config->nccl_stream)
ncclCheck(ncclGroupEnd());
```

### [llnl/professor](../../analyses/llnl__professor.md)

- 근거: [src/professor/mltrainer.py · main (ZeroRedundancyOptimizer, PROF_PLAIN_ADAM)](https://github.com/llnl/professor/blob/975725b04c3bfe1233cfe448ef41852bc36ec8d0/src/professor/mltrainer.py)
- 학습에 쓰는 법: Adam 상태 메모리를 GPU 수로 나눠 더 큰 모델·배치를 올린다.
- 함정: 복소수 파라미터는 별도 처리가 필요해 주석으로 미뤄 둠.

### [pytorch/torchtitan](../../analyses/pytorch__torchtitan.md)

- 근거: [torchtitan/distributed/fsdp.py · get_fsdp_reshard_after_forward_policy / fully_shard / MixedPrecisionPolicy](https://github.com/pytorch/torchtitan/blob/e5d06e9546f3abb5ed807706765b902e0e568fd8/torchtitan/distributed/fsdp.py)
- 학습에 쓰는 법: 단일 노드 다중 GPU 학습의 기본값. 블록 단위 래핑으로 all-gather를 블록 계산과 겹침.
- 함정: PP와 함께면 reshard_after_forward 정책이 달라진다(pp_enabled 인자).

```
# As an optimization, do not reshard_after_forward the last layers
# by default since FSDP would prefetch them immediately.
```

### [ref/google](../../analyses/ref__google.md)

- 근거: [https://arxiv.org/abs/2503.19786 · Section 2.4 Compute Infrastructure](https://github.com/ref/google/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2503.19786)
- 학습에 쓰는 법: Gemma 3 1B~27B, TPUv5e 512 ~ TPUv5p 6144칩

### [stanford-cs336/assignment2-systems](../../analyses/stanford-cs336__assignment2-systems.md)

- 근거: [tests/adapters.py · get_fsdp(compute_dtype) / get_sharded_optimizer](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/tests/adapters.py), [tests/test_fsdp.py · FSDP 테스트](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/tests/test_fsdp.py), [tests/test_sharded_optimizer.py · 샤딩 옵티마이저 테스트](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/tests/test_sharded_optimizer.py)
- 학습에 쓰는 법: 큰 정책·월드모델 학습에서 옵티마이저 상태를 GPU 수로 나눈다
- 함정: bf16로 통신하고 마스터 가중치는 fp32 유지

```
compute_dtype: optional torch.dtype
    If provided, weights are cast to this dtype before communication
    and compute, saving bandwidth. Master weights stay in fp32.
```

