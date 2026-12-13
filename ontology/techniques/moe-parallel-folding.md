# Parallel Folding: different parallel configs for attention and MoE layers (e.g. attention TP4, MoE ETP1 with large EP) (`moe-parallel-folding`)

- Category: `parallelism-model`
- Bottleneck: `communication`
- Repositories: 1

Also known as: Parallel Folding - different parallel settings for attention and MoE layers (e.g., attention TP4, MoE ETP1 and large EP)

## Cases

### [ref/nvidia](../../analyses/ref__nvidia-nvfp4-fp8-megatron-moe.md)

- Evidence: [https://arxiv.org/abs/2603.07685 · Parallel Folding](https://arxiv.org/abs/2603.07685)
- Effect: claim: EP all-to-all share 30-40% -> under 5% (including overlap), 93% of expert communication overlapped; source: https://arxiv.org/html/2603.07685v2; conditions: DeepSeek-V3 H100
- Use in training: Decouple the optimal parallelization of the MoE and dense parts.
- Pitfalls: DeepEP overlap uses 20 SMs per GPU, losing ~20% of GEMM efficiency

