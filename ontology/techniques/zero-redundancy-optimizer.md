# FSDP2 (fully_shard, DTensor shards) per-block wrapping + MixedPrecisionPolicy (param bf16) (`zero-redundancy-optimizer`)

- Category: `parallelism-data`
- Bottleneck: `communication`, `compute-bound`, `memory-capacity`, `optimizer-state-memory`
- Repositories: 13

Also known as: Adam + pure DP max model = HBM/10 parameters rule, and FSDP (ZeRO-3) cost / DDP Shampoo ZeRO-1 — distribute preconditioner state and compute within num_trainers_per_group / DeepSpeed ZeRO integration + Megatron TP/PP 3D parallelism / Distributed optimizer - reduce-scatter the gradient buffer into per-DP-rank shards, keep FP32 master and Adam state only for the shard, all-gather parameters after the update (can overlap with the next forward) / FSDP (weight sharding, unfold by all-gather for compute, gradients by reduce-scatter) + sharded optimizer state (ZeRO-1) / FSDP2 (fully_shard, DTensor shards) block-level wrapping + MixedPrecisionPolicy (param bf16, reduce fp32) + the last layer is not resharded after forward / LowLevelZero (ZeRO-1/2), Gemini (ZeRO-3+offload), TorchFSDP plugins / Shard optimizer state across ranks (ZeroRedundancyOptimizer) / ZeRO 1/2/3 shards optimizer state -> +grads -> +params per DP rank, with contiguous grad buffers and IPG bucket reduce / ZeRO-1 — gradient ReduceScatter (ncclAvg) shards optimizer state and master per rank / ZeRO-1 — shard optimizer state across DP ranks (optim/zero.py) / ZeRO-3 sharding of optimizer state, with multi-pod data-replica reduction over DCN / fully_shard per layer, reshard_after_forward=False only for the last layer

## Cases

### [EleutherAI/gpt-neox](../../analyses/EleutherAI__gpt-neox.md)

- Evidence: [configs/ · zero_optimization config](https://github.com/EleutherAI/gpt-neox/blob/4b7d32bb7f6b96ce3ff6014b83a174a4448043d4/configs/)
- Use in training: Pick the parallelism combo via config file.

### [NVIDIA/Megatron-LM](../../analyses/NVIDIA__Megatron-LM.md)

- Evidence: [megatron/core/optimizer/distrib_optimizer.py · DistributedOptimizer](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/optimizer/distrib_optimizer.py), [megatron/core/distributed/param_and_grad_buffer.py · start_param_sync (overlap_param_gather)](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/distributed/param_and_grad_buffer.py)
- Use in training: Divide Adam state memory by the DP size.
- Pitfalls: Checkpoints need a reshardable format so they can be read even if the DP size changes.

### [deepspeedai/DeepSpeed](../../analyses/deepspeedai__DeepSpeed.md)

- Evidence: [deepspeed/runtime/zero/stage_1_and_2.py · DeepSpeedZeroOptimizer (contiguous_gradients, reduce_bucket_size=500000000, overlap_comm)](https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/deepspeed/runtime/zero/stage_1_and_2.py), [deepspeed/runtime/zero/stage3.py · DeepSpeedZeroOptimizer_Stage3](https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/deepspeed/runtime/zero/stage3.py)
- Use in training: On single-node multi-GPU, divide large-model Adam memory by GPU count.
- Pitfalls: overlap_comm defaults to False; enable it to overlap reduce with backward.
- Pitfalls: Default bucket of 500M elements must be reduced if memory is tight.

### [facebookresearch/lingua](../../analyses/facebookresearch__lingua.md)

- Evidence: [lingua/distributed.py · default_fsdp_grouping_plan](https://github.com/facebookresearch/lingua/blob/437d680e521873bb5971067148a69587790da853/lingua/distributed.py)
- Use in training: The last layer is reused immediately at the start of backward, so don't re-gather it.

### [facebookresearch/optimizers](../../analyses/facebookresearch__optimizers.md)

- Evidence: [distributed_shampoo/distributor/shampoo_ddp_distributor.py · DDPDistributor](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/distributor/shampoo_ddp_distributor.py)
- Use in training: Divide optimizer memory by the group size.
- Pitfalls: num_trainers_per_group does not affect quality, trades comm for compute — sweep 8/16/32/64

### [hpcaitech/ColossalAI](../../analyses/hpcaitech__ColossalAI.md)

- Evidence: [colossalai/booster/plugin/low_level_zero_plugin.py · LowLevelZeroPlugin](https://github.com/hpcaitech/ColossalAI/blob/5c50b03a0f770adb0accb193d1e44ba3f82bd0b4/colossalai/booster/plugin/low_level_zero_plugin.py), [colossalai/booster/plugin/gemini_plugin.py · GeminiPlugin](https://github.com/hpcaitech/ColossalAI/blob/5c50b03a0f770adb0accb193d1e44ba3f82bd0b4/colossalai/booster/plugin/gemini_plugin.py)
- Use in training: Compare parallel strategies by swapping plugins.

### [huggingface/nanotron](../../analyses/huggingface__nanotron.md)

- Evidence: [src/nanotron/optim/zero.py · ZeroDistributedOptimizer](https://github.com/huggingface/nanotron/blob/a1d47c7ef0f2442a25871e9d5aa4105313d1c37a/src/nanotron/optim/zero.py)
- Use in training: Saves Adam memory.

### [jax-ml/scaling-book](../../analyses/jax-ml__scaling-book.md)

- Evidence: [training.md · num_params = HBM per device / 10](https://github.com/jax-ml/scaling-book/blob/173fb0851d7e654872f0327aff2e17607cf24106/training.md)
- Use in training: First compute whether model and optimizer state fit in GPU memory
- Pitfalls: Lower bound excluding activation memory and checkpoints

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- Evidence: [llmc/zero.cuh · multi_gpu_async_reduce_gradient / set_zero_configs](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/zero.cuh)
- Use in training: In data parallel, split Adam m and v across ranks to save memory.
- Pitfalls: ncclGroupStart/End batches communication of many tensors into one NCCL kernel.

```
cudaCheck(cudaStreamWaitEvent(config->nccl_stream, config->compute_nccl_sync));
ncclCheck(ncclGroupStart()); // aggregate all pointers in a single NCCL GPU kernel.
... ncclReduceScatter(..., ncclFloatX, ncclAvg, config->nccl_comm, config->nccl_stream)
ncclCheck(ncclGroupEnd());
```

### [llnl/professor](../../analyses/llnl__professor.md)

- Evidence: [src/professor/mltrainer.py · main (ZeroRedundancyOptimizer, PROF_PLAIN_ADAM)](https://github.com/llnl/professor/blob/975725b04c3bfe1233cfe448ef41852bc36ec8d0/src/professor/mltrainer.py)
- Use in training: Divide Adam state memory by GPU count to fit larger models and batches.
- Pitfalls: Complex-valued params need separate handling; deferred in a comment.

### [pytorch/torchtitan](../../analyses/pytorch__torchtitan.md)

- Evidence: [torchtitan/distributed/fsdp.py · get_fsdp_reshard_after_forward_policy / fully_shard / MixedPrecisionPolicy](https://github.com/pytorch/torchtitan/blob/e5d06e9546f3abb5ed807706765b902e0e568fd8/torchtitan/distributed/fsdp.py)
- Use in training: The default for single-node multi-GPU training. Block-level wrapping overlaps all-gather with block compute.
- Pitfalls: With PP, the reshard_after_forward policy differs (pp_enabled argument).

```
# As an optimization, do not reshard_after_forward the last layers
# by default since FSDP would prefetch them immediately.
```

### [ref/google](../../analyses/ref__google.md)

- Evidence: [https://arxiv.org/abs/2503.19786 · Section 2.4 Compute Infrastructure](https://arxiv.org/abs/2503.19786)
- Use in training: Gemma 3 1B-27B, TPUv5e 512 to TPUv5p 6144 chips

### [stanford-cs336/assignment2-systems](../../analyses/stanford-cs336__assignment2-systems.md)

- Evidence: [tests/adapters.py · get_fsdp(compute_dtype) / get_sharded_optimizer](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/tests/adapters.py), [tests/test_fsdp.py · FSDP tests](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/tests/test_fsdp.py), [tests/test_sharded_optimizer.py · sharded optimizer tests](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/tests/test_sharded_optimizer.py)
- Use in training: In large policy and world-model training, divide optimizer state by the number of GPUs
- Pitfalls: Communicate in bf16 and keep master weights in fp32

```
compute_dtype: optional torch.dtype
    If provided, weights are cast to this dtype before communication
    and compute, saving bandwidth. Master weights stay in fp32.
```

