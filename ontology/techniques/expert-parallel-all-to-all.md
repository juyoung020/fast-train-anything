# Permute MoE tokens by expert, dispatch/combine via all-to-all (or DeepEP/HybridEP), fused permute overlapped with shared experts (`expert-parallel-all-to-all`)

- Category: `parallelism-model`
- Bottleneck: `communication`, `gpu-idle`, `load-imbalance`
- Repositories: 2

Also known as: Permute MoE tokens per expert, then dispatch and combine with all-to-all (or DeepEP/HybridEP), with fused permute and shared-expert overlap / Split all-to-all and the expert FFN into degree pieces along the capacity axis and overlap them in a pipeline

## Cases

### [NVIDIA/Megatron-LM](../../analyses/NVIDIA__Megatron-LM.md)

- Evidence: [megatron/core/transformer/moe/token_dispatcher.py · MoEAlltoAllTokenDispatcher / MoEAllGatherTokenDispatcher (moe_permute_fusion, moe_shared_expert_overlap)](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/transformer/moe/token_dispatcher.py)
- Use in training: Expert-axis parallelism when training MoE policies/models.
- Pitfalls: Benchmark figures assume forced-balanced routing - real imbalanced routing is slower.

### [microsoft/Tutel](../../analyses/microsoft__Tutel.md)

- Evidence: [tutel/impls/overlap.py · a2a_ffn_overlap_forward](https://github.com/microsoft/Tutel/blob/f6610fd55b6b694ad9f033306b87cf37468f87c3/tutel/impls/overlap.py)
- Use in training: Hide EP communication behind expert compute.

```
split_size = input.shape[split_dim] // a2a_ffn_overlap_degree
input_split = input.split(split_size, dim=split_dim)
```

