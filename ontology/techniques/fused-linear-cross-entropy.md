# LM head matmul + CE per token chunk: build only chunk logits, compute loss and gradients immediately, reuse the logit buffer (`fused-linear-cross-entropy`)

- Category: `kernel-fusion`
- Bottleneck: `activation-memory`, `memory-bandwidth`, `memory-capacity`
- Repositories: 5

Also known as: Do the output projection (LM head) inside chunks and sum the per-chunk cross-entropy, compiling only the CE function / LM head matmul + CE per token chunk — build only chunk logits, compute loss and gradient immediately, reuse the logits buffer / LM-head matmul and cross-entropy/log-probability in one kernel (no logit tensor created) / Project hidden→vocab per vocab tile, accumulating only online logsumexp stats (no full logits) / Target logit via indexed dot product, logsumexp reduced on the fly inside matmul tiles (logits never materialized)

## Cases

### [apple-aiml-research/ml-cross-entropy](../../analyses/apple-aiml-research__ml-cross-entropy.md)

- Evidence: [cut_cross_entropy/cce_lse_forward.py · _cce_lse_forward_kernel](https://github.com/apple-aiml-research/ml-cross-entropy/blob/3de376c106a1916bc5e1b619f9c77c87a461ee1c/cut_cross_entropy/cce_lse_forward.py), [cut_cross_entropy/indexed_dot.py · indexed_neg_dot_forward_kernel](https://github.com/apple-aiml-research/ml-cross-entropy/blob/3de376c106a1916bc5e1b619f9c77c87a461ee1c/cut_cross_entropy/indexed_dot.py)
- Effect: claim: Gemma 2 2B loss memory 24GB -> 1MB, classifier-head training memory 28GB -> 1GB; source: README.md; conditions: paper settings
- Use in training: Eliminate loss-stage memory in large-vocab models to grow batch and sequence length
- Pitfalls: Memory savings and speed gains come together only when |V| >> D

### [huggingface/trl](../../analyses/huggingface__trl.md)

- Evidence: [trl/kernels/chunked_logprob.py · _forward_kernel](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/kernels/chunked_logprob.py), [trl/kernels/chunked_logprob.py · _addmm_fp32](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/kernels/chunked_logprob.py)
- Use in training: Compute GRPO log-probs and entropy without [token, vocab] logits, cutting peak memory for large-vocab models
- Pitfalls: Rounding vocab-chunk products to bf16 before summing biases entropy downward over tens of steps → addmm out_dtype=float32
- Pitfalls: Extra outputs like entropy/top1 computed only on request via constexpr flags

```
# One program per token: fold one vocabulary chunk of its logits into the running online-logsumexp statistics
new_m = tl.maximum(m, tl.max(z, axis=0))
rescale = tl.exp(m - new_m)
e = tl.where(mask, tl.exp(z - new_m), 0.0)
s = s * rescale + tl.sum(e, axis=0)
```

### [linkedin/Liger-Kernel](../../analyses/linkedin__Liger-Kernel.md)

- Evidence: [src/liger_kernel/ops/fused_linear_cross_entropy.py · fused_linear_cross_entropy_forward (inc_factor, chunk_size, logits_storage)](https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/src/liger_kernel/ops/fused_linear_cross_entropy.py)
- Effect: claim: up to 80% memory reduction for post-training losses; source: README.md; conditions: DPO/ORPO etc., Fused Linear family
- Use in training: Split logits/loss of large-vocab or large-action-space policies into chunks to cut peak memory and grow the batch
- Pitfalls: grad_weight accumulates in FP32 (addmm out_dtype on Ampere+) — BF16 accumulation loses precision
- Pitfalls: Too-small chunks hurt GEMM efficiency -> chunk size is a power of two fit to the memory budget via the V/H ratio

```
inc_factor = triton.cdiv(V, chunk_mem_const * H)
chunk_size = triton.next_power_of_2(triton.cdiv(BT, inc_factor))
for chunk_id in range(num_chunks):
    torch.mm(_input_chunk, weight.t(), out=logits_chunk)     # chunk x V only
    liger_cross_entropy_kernel[(end_idx - start_idx,)](X_ptr=logits_chunk, ...)  # gradient written in place of logits
    torch.mm(grad_logits_chunk, weight, out=grad_input[start_idx:end_idx])
    torch.addmm(grad_weight, grad_logits_chunk.t(), _input_chunk, out=grad_weight)
```

### [meta-pytorch/torchtune](../../analyses/meta-pytorch__torchtune.md)

- Evidence: [torchtune/modules/loss/cross_entropy_loss.py · LinearCrossEntropyLoss.compute_cross_entropy / apply_compile_strategy](https://github.com/meta-pytorch/torchtune/blob/adf8db3311f433ad0cf1cd4cf2792e9aa284ea52/torchtune/modules/loss/cross_entropy_loss.py)
- Use in training: Keep only a chunk (default 8) alive instead of the full [B,T,V] logits to reduce the loss peak
- Pitfalls: Compiling through the chunk split actually increases memory
- Pitfalls: Compile is skipped when masking and tensor parallelism are used together

```
def apply_compile_strategy(self, *args, **kwargs):
    """Applies compile only to the compute_cross_entropy function.
    If compiling CE + chunking operation together, memory requirement is higher."""
logits = self.linear_projection(hidden_chunk)  # [num_valid, vocab_size]
```

### [verl-project/verl](../../analyses/verl-project__verl.md)

- Evidence: [verl/workers/kernel/linear_cross_entropy/tilelang/lce_cuda.py · linear_cross_entropy_fwd_mainloop_sm90](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/workers/kernel/linear_cross_entropy/tilelang/lce_cuda.py), [verl/workers/kernel/linear_cross_entropy/liger/lce_kernel.py · (Liger version)](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/workers/kernel/linear_cross_entropy/liger/lce_kernel.py)
- Use in training: Compute policy log-probabilities without a [T, V] logit tensor to enlarge micro-batches in large-vocabulary-model RL
- Pitfalls: Split the vocabulary across CTAs (num_splits) and merge partial statistics again

```
hidden_shared = T.alloc_shared([effective_num_stages, BLOCK_M, BLOCK_K], dtype)
weight_shared = T.alloc_shared([effective_num_stages, BLOCK_N // 2, BLOCK_K], dtype)
local_max = T.alloc_fragment([BLOCK_M], T.float32)
T.use_swizzle(16)
```

