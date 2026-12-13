# unslothai/unsloth — accelerating single-GPU LLM fine-tuning

## Overview
A library that replaces the forward and backward passes of LoRA/QLoRA fine-tuning with **hand-derived autograd.Function + Triton kernels** instead of PyTorch's automatic differentiation graph. The training core is `unsloth/kernels/` (cross entropy, RMSNorm, RoPE, SwiGLU/GEGLU, fast_lora, MoE grouped GEMM, NF4/FP8/NVFP4 dequantization). It has since grown to a local UI (Studio) and inference, so the repository is very large.

## Speed claims
| Claim | Source | Condition |
|---|---|---|
| 2x faster and 70% less VRAM | README.md | Baseline and hardware not stated (marketing figure) |
| 8192 chunk with 4 warps is 1.5–1.9x faster than 65536 chunk with 32 warps | comment in kernels/cross_entropy_loss.py | B200, bf16, vocab 128K–262K |
| The same 8192/4 setting is 1.09–1.41x on sm120 | same file | RTX PRO 6000 |

## Techniques
### 1. LoRA block fused autograd (fused-lora-autograd)
- Bottleneck: the default PEFT path does the base matmul, A matmul, B matmul and the addition separately, saving the activation of each.
- Implementation: `LoRA_MLP`/`LoRA_QKV`/`LoRA_W` compute the gradient of the whole SwiGLU MLP directly. The docstring has the formula dC/dAg = X.T @ (D @ W.T * df * g) @ B.T as is. `matmul_lora` shares X@A across Q/K/V (`_shared_XA`), accumulates gradients in place with `addmm_`, and the dX of the NF4 base goes straight from the dequantization cache with `nf4_addmm_`.
- Pitfalls: fusion is turned off with dropout, lora_bias, DTensor or forward-mode AD. On gfx12 bf16, if K is not a multiple of 64 there are out-of-range reads (tail split `_tokens_addmm_`).
- Use in training: even for a small policy network, making "one layer group = one hand-derived backward" reduces intermediate-tensor storage and the kernel count.

### 2. Global dequantization buffer (dequant-scratch-buffer-reuse)
`fast_dequantize(use_global_buffer=True)` allocates one `WEIGHT_BUFFERS` per device at the maximum size with `resize_` and overwrites it for each layer with `view(shape)`. No allocator round trips, and peak memory is one layer's worth. Double quantization (absmax requantized to 8 bits) first unpacks absmax with `cdequantize_blockwise_fp32` and then `+offset`.

### 3. Vocabulary-chunked cross entropy (chunked-vocab-logsumexp)
```
256K vocab divided in 4 chunks  |-65536-| x4
logsumexp(chunked_logsumexp) - x
```
- Split a row into a (row, chunk) grid, each program writes a chunk logsumexp, and then they are reduced again. Lower register pressure gives 1.5–1.9x on B200.
- Numerics: the label gradient exp(x-lse)-1 becomes 0 for confident labels → `_expm1_neg(loss)` (Kahan trick, only tl.exp/tl.log without libdevice). The loss is computed exactly with softplus(lse_others - x).
- The label range check is `torch._assert_async`: no host synchronization.

### 4. Per-generation measured tile table (per-arch-measured-tile-table)
`_CHUNKED_FORWARD_CONFIGS = {(7,5):(16384,8), (8,0):(16384,8,≤163840), (10,0):(8192,4), (12,0):(8192,4)}`, and `evict_first` cache hints only on T4, L4 and A100 (a loss on H100 and B200). Deterministic with no runtime autotune.

### 5. RMSNorm saves only rstd (save-rstd-recompute-norm)
The forward saves only a per-row `inv_var` scalar with `tl.store(r, inv_var)`, and the backward recomputes the normalized values. dW uses per-program fp32 partial sums (the fla-org approach), so no atomics. WARPS is set so that multi-row kernels reproduce the reduction order of the single-row kernel bit for bit on AMD/NVIDIA.

### 6. MoE grouped GEMM (fused-moe-grouped-gemm-permute)
Expert loop → one grouped-GEMM kernel. The token → expert-order gather is fused into the first GEMM prologue (PERMUTE_X), the reverse-order scatter into the second GEMM epilogue (PERMUTE_Y), and the top-k weight multiplication into the epilogue (inference only). W is loaded with `tl.make_tensor_descriptor` TMA. Each of the 6 forward and backward GEMMs needs its own configuration → autotune.

### 7. Checkpointed-activation CPU offload (activation-checkpoint-cpu-offload)
`Unsloth_Offloaded_Gradient_Checkpointer`: the implementation is in the unsloth_zoo repository, and only imports and patches are here.

## Verification and measurement
- MoE: a test comparing forward and backward passes against the reference implementation, measured on H100 with `benchmark_fused_moe.py --autotune`.
- RMSNorm: bit-level reproduction of the reduction order.

## Anti-patterns
- The assumption that a big BLOCK and many warps are faster is wrong on B200 (registers).
- The 2x and 70% claims come with no reproduction script or baseline stated.

## Sources
- https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/cross_entropy_loss.py
- https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/fast_lora.py
- https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/utils.py
- https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/rms_layernorm.py
- https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/moe/grouped_gemm/kernels/forward.py
- https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/moe/README.md
- https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/models/_utils.py
