# PipelineEngine AllForwardAllBackward / OneForwardOneBackward engines (`interleaved-1f1b-pipeline`)

- Category: `parallelism-model`
- Bottleneck: `activation-memory`, `load-imbalance`, `memory-capacity`
- Repositories: 4

Also known as: Choose a torch.distributed.pipelining schedule (1F1B, Interleaved 1F1B, ZeroBubble, etc.) / Pipeline 1F1B (warmup of PP-rank-1 forwards, then one-forward-one-backward) + virtual-stage interleaving to shrink the bubble / PipelineEngine AllForwardAllBackward / OneForwardOneBackward engines; TensorPointer marks tensors on other ranks / Two schedules, AFAB (all forward then all backward) and 1F1B (warmup min(PP-rank-1, num accumulations))

## Cases

### [NVIDIA/Megatron-LM](../../analyses/NVIDIA__Megatron-LM.md)

- Evidence: [megatron/core/pipeline_parallel/schedules.py · get_pp_rank_microbatches / forward_backward_pipelining_with_interleaving](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/pipeline_parallel/schedules.py)
- Use in training: When many layers must be split across GPUs. Microbatch count >= stage count keeps the bubble small.
- Pitfalls: Interleaving increases p2p communication count - use with overlap_p2p_comm.

```
num_warmup_microbatches = (pipeline_parallel_size - pipeline_parallel_rank - 1) * 2
num_warmup_microbatches += (num_model_chunks - 1) * microbatch_group_size_per_vp_stage
```

### [huggingface/nanotron](../../analyses/huggingface__nanotron.md)

- Evidence: [src/nanotron/parallel/pipeline_parallel/engine.py · OneForwardOneBackwardPipelineEngine](https://github.com/huggingface/nanotron/blob/a1d47c7ef0f2442a25871e9d5aa4105313d1c37a/src/nanotron/parallel/pipeline_parallel/engine.py)
- Use in training: When pipelining is needed.

### [huggingface/picotron](../../analyses/huggingface__picotron.md)

- Evidence: [picotron/pipeline_parallel/pipeline_parallel.py · train_step_pipeline_afab / train_step_pipeline_1f1b](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/pipeline_parallel/pipeline_parallel.py)
- Use in training: For learning/comparing pipeline schedules.
- Pitfalls: AFAB accumulates activations for every microbatch.

### [pytorch/torchtitan](../../analyses/pytorch__torchtitan.md)

- Evidence: [torchtitan/distributed/pipeline_parallel.py · pipeline schedule build](https://github.com/pytorch/torchtitan/blob/e5d06e9546f3abb5ed807706765b902e0e568fd8/torchtitan/distributed/pipeline_parallel.py)
- Effect: claim: On 405B 512 GPUs, 1F1B 100 -> Interleaved 1F1B 128 TPS/GPU, memory 82.5->72.7 GiB; source: docs/benchmarks/llama3_h100_202412_torchtitan.md; conditions: FSDP8 TP8 PP8
- Use in training: If PP is needed, start with interleaved.

