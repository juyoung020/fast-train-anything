# Recompute only memory-heavy, low-FLOP parts like attention core (recompute-granularity selective), RNG state tracker replays dropout (`selective-activation-recompute`)

- Category: `memory-saving`
- Bottleneck: `activation-memory`, `compute-bound`, `memory-capacity`
- Repositories: 8

Also known as: Compute the activation save vs recompute tradeoff in FLOPs and memory / Declaratively specify per-block remat policy (save region, recompute region, CPU offload, quantized storage), with per-block-FQN overrides / Do not store all RMSNorm, the MLA up-projection and the MoE SwiGLU output, and recompute them in backward / During checkpointing, save only attention outputs and recompute the rest / Fine-grained recomputation - recompute only MLA up-proj, SwiGLU and LayerNorm / Op-level SAC policy — save only mm, _scaled_mm, flash attention and reduce_scatter outputs (MUST_SAVE), recompute the rest / Recompute only cheap activations (GELU, LayerNorm outputs) during backward and share buffers across layers / Recompute only memory-heavy, FLOP-light parts such as the attention core (recompute-granularity selective), reproducing dropout with an RNG state tracker

## Cases

### [NVIDIA/Megatron-LM](../../analyses/NVIDIA__Megatron-LM.md)

- Evidence: [megatron/core/tensor_parallel/random.py · CudaRNGStatesTracker / CheckpointWithoutOutput](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/tensor_parallel/random.py)
- Use in training: When activation memory is the bottleneck, try selective recompute before full recompute.
- Pitfalls: On recompute, the per-TP-rank RNG state must be restored exactly for dropout to match.

### [facebookresearch/lingua](../../analyses/facebookresearch__lingua.md)

- Evidence: [lingua/distributed.py · default_no_recompute_ops / get_default_policy](https://github.com/facebookresearch/lingua/blob/437d680e521873bb5971067148a69587790da853/lingua/distributed.py)
- Use in training: Keep only expensive GEMM/attention/comm results and recompute elementwise ops to save memory.

```
return (CheckpointPolicy.MUST_SAVE if func in no_recompute_ops
        else CheckpointPolicy.PREFER_RECOMPUTE)
```

### [huggingface/trl](../../analyses/huggingface__trl.md)

- Evidence: [docs/source/reducing_memory_usage.md · Selective activation checkpointing](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/docs/source/reducing_memory_usage.md)
- Use in training: For long context, avoid recomputing only the costliest attention to recover most checkpoint slowdown (one extra hidden-size tensor per layer)
- Pitfalls: Forces non-reentrant checkpointing

### [jax-ml/scaling-book](../../analyses/jax-ml__scaling-book.md)

- Evidence: [transformers.md · gradient checkpointing / rematerialization section](https://github.com/jax-ml/scaling-book/blob/173fb0851d7e654872f0327aff2e17607cf24106/transformers.md)
- Use in training: Decide which activations to drop in long-sequence policy training by FLOPs cost

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- Evidence: [train_gpt2.cu · fill_in_activation_sizes (recompute 0|1|2), gpt2_backward (re-calls gelu_forward)](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.cu)
- Use in training: When memory limits batch size, recompute elementwise activations before anything matmul-based.
- Pitfalls: Default recompute=1 (GELU only). Including LayerNorm (2) costs extra compute.

```
// if recompute >= 1 then we will recompute gelu_forward during backward and use this as scratch buffer
tensors[11] = TENSOR_SPEC(data->fch_gelu, (recompute < 1) ? L * B * T * 4*C : B * T * 4*C);
```

### [pytorch/torchtitan](../../analyses/pytorch__torchtitan.md)

- Evidence: [torchtitan/distributed/activation_remat.py · BlockRematOverride / block_policy (save_regions, recompute_regions, offload_regions, quantization)](https://github.com/pytorch/torchtitan/blob/e5d06e9546f3abb5ed807706765b902e0e568fd8/torchtitan/distributed/activation_remat.py)
- Use in training: Different recompute and offload policy per layer - e.g., offload only front blocks.
- Pitfalls: Quantized storage changes numerics (comment: Changes numerics).

### [ref/deepseek](../../analyses/ref__deepseek.md)

- Evidence: [https://arxiv.org/abs/2412.19437 · 3.2.3 Recomputation](https://arxiv.org/abs/2412.19437)
- Use in training: Recompute only the cheap ops.

### [ref/nvidia](../../analyses/ref__nvidia-nvfp4-fp8-megatron-moe.md)

- Evidence: [https://arxiv.org/html/2603.07685v2 · 4.1.4 Table 4](https://arxiv.org/html/2603.07685v2)
- Effect: claim: 42.4 GB saved per GPU, compute overhead under 5%; source: https://arxiv.org/html/2603.07685v2; conditions: DeepSeek-V3 256 GPUs
- Use in training: Recompute only the cheap ops.

