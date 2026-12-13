# AsyncTP: decompose TP all-gather/reduce-scatter into chunks overlapped with GEMM via symmetric memory (micro-pipelining) (`collective-matmul-ring-overlap`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `network-bandwidth`
- Repositories: 3

Also known as: AsyncTP - decompose TP's all-gather/reduce-scatter into chunks with GEMM and overlap them via symmetric memory (micro-pipelining) / In TP linear layers, split all-gather into a bidirectional ppermute ring overlapped with chunked matmuls; pre-permute rhs / Overlap tensor-parallel all-gather/reduce-scatter with GEMM and fix the NCCL channel and CTA counts

## Cases

### [AI-Hypercomputer/JetStream](../../analyses/AI-Hypercomputer__JetStream.md)

- Evidence: [experimental/jax/inference/kernel/linear/tpu/collective_matmul.py · prepare_rhs_for_all_gather_collective_matmul, fwd_lhs/bwd_lhs ppermute](https://github.com/AI-Hypercomputer/JetStream/blob/acd4f5ad50ed2fb38e0e5bd7defd81e34a62706c/experimental/jax/inference/kernel/linear/tpu/collective_matmul.py)
- Use in training: In TP training, hide exposed AG->matmul communication behind compute at each ring step
- Pitfalls: File comment: based on collective-permute, so it works poorly on GPU (XLA issue 10640)

### [mlcommons/training_results_v6.0](../../analyses/mlcommons__training_results_v6.0.md)

- Evidence: [NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/config_common.sh · MC_TP_OVERLAP_AG, MC_TP_OVERLAP_RS, NCCL_MIN_CTAS](https://github.com/mlcommons/training_results_v6.0/blob/eabf23a07b2a0c60a289ff871dc3a46fff0d0421/NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/config_common.sh), [NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/conf/tp_overlap/h100tp4mbs1.yaml · per-layer overlap method](https://github.com/mlcommons/training_results_v6.0/blob/eabf23a07b2a0c60a289ff871dc3a46fff0d0421/NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/conf/tp_overlap/h100tp4mbs1.yaml)
- Use in training: In multi-GPU training, state the communication channel count and priority explicitly to control contention with compute SMs
- Pitfalls: Overlap config files are separate per GPU and TP size (h100tp2/tp4/tp8, b100)

```
export NCCL_MIN_P2P_NCHANNELS=32; export NCCL_MIN_CTAS=32
export MC_TP_OVERLAP_AG=True; export MC_TP_OVERLAP_RS=True
export TORCH_NCCL_HIGH_PRIORITY=1; export NCCL_NVLS_ENABLE=1
```

### [pytorch/torchtitan](../../analyses/pytorch__torchtitan.md)

- Evidence: [docs/benchmarks/asyncTP_llama3_h100_2025-06_torchtitan.md · Async TP speedup table](https://github.com/pytorch/torchtitan/blob/e5d06e9546f3abb5ed807706765b902e0e568fd8/docs/benchmarks/asyncTP_llama3_h100_2025-06_torchtitan.md)
- Effect: claim: bf16 1.09~1.10x, float8 tensorwise 1.10~1.16x; source: docs/benchmarks/asyncTP_llama3_h100_2025-06_torchtitan.md; conditions: Llama3 H100
- Use in training: A compiler pass that hides communication inside GEMM when using TP.
- Pitfalls: torch.compile is required (fused via pattern matching).

