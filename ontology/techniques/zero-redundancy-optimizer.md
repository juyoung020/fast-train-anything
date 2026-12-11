# 옵티마이저 상태를 rank 간 분할(ZeroRedundancyOptimizer) (`zero-redundancy-optimizer`)

- 분류: `parallelism-data`
- 병목: `communication`, `compute-bound`, `memory-capacity`, `optimizer-state-memory`
- 사용 저장소: 5개 · 씨앗 목록에 없는 새 기법

다른 이름: DDP Shampoo ZeRO-1 — 전처리 상태·계산을 num_trainers_per_group 안에서 분산 / ZeRO 1/2/3 — 옵티마이저 상태 → +기울기 → +파라미터를 DP 랭크별로 샤딩, 연속 기울기 버퍼·IPG 버킷 reduce / ZeRO-1 — 기울기 ReduceScatter(ncclAvg)로 옵티마이저 상태·마스터를 랭크별 샤드 / 분산 옵티마이저 — 기울기 버퍼를 DP 랭크별 샤드로 reduce-scatter, FP32 마스터·Adam 상태는 샤드만, 갱신 후 파라미터 all-gather(다음 정방향과 겹침 가능) / 옵티마이저 상태를 rank 간 분할(ZeroRedundancyOptimizer)

## 사례

### [NVIDIA/Megatron-LM](../../analyses/NVIDIA__Megatron-LM.md)

- 근거: [megatron/core/optimizer/distrib_optimizer.py · DistributedOptimizer](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/optimizer/distrib_optimizer.py), [megatron/core/distributed/param_and_grad_buffer.py · start_param_sync (overlap_param_gather)](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/distributed/param_and_grad_buffer.py)
- 학습에 쓰는 법: Adam 상태 메모리를 DP 수로 나눈다.
- 함정: 체크포인트는 DP 크기가 바뀌어도 읽히도록 reshardable 형식 필요.

### [deepspeedai/DeepSpeed](../../analyses/deepspeedai__DeepSpeed.md)

- 근거: [deepspeed/runtime/zero/stage_1_and_2.py · DeepSpeedZeroOptimizer (contiguous_gradients, reduce_bucket_size=500000000, overlap_comm)](https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/deepspeed/runtime/zero/stage_1_and_2.py), [deepspeed/runtime/zero/stage3.py · DeepSpeedZeroOptimizer_Stage3](https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/deepspeed/runtime/zero/stage3.py)
- 학습에 쓰는 법: 단일 노드 다중 GPU에서 큰 모델 Adam 메모리를 GPU 수로 나눔.
- 함정: overlap_comm 기본 False — 켜야 역전파와 reduce가 겹친다.
- 함정: 버킷 500M 원소 기본값은 메모리 여유 없으면 줄여야.

### [facebookresearch/optimizers](../../analyses/facebookresearch__optimizers.md)

- 근거: [distributed_shampoo/distributor/shampoo_ddp_distributor.py · DDPDistributor](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/distributor/shampoo_ddp_distributor.py)
- 학습에 쓰는 법: 옵티마이저 메모리를 그룹 크기로 나눈다.
- 함정: num_trainers_per_group 은 품질 무관, 통신/계산 교환 — 8·16·32·64 탐색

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

