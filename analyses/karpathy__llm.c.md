# karpathy/llm.c — pure C/CUDA GPT-2/3 pretraining

## Overview
Trains GPT-2 (124M~1.6B) in C/CUDA without PyTorch. The root `train_gpt2.cu` is the practical version using cuBLASLt and cuDNN, `dev/cuda/` is teaching material with naive→optimal versions per kernel, and `test_gpt2.cu` is the PyTorch comparison. A rare repository where register- and memory-level tricks are all visible in short code.

## Speed claims
| Claim | Source | Condition |
|---|---|---|
| About 7% faster than PyTorch Nightly | README.md | GPU and settings not stated |

## Techniques
### 1. Packed128: dtype-agnostic 128-bit loads (`llmc/cuda_utils.cuh`)
Bottleneck: instruction count and bandwidth of elementwise kernels. `int4` is memcpy'd into a `alignas(16)` struct so that 8 elements in BF16 or 4 in FP32 are read with one LDG.128.
```cpp
template<class ElementType> struct alignas(16) Packed128 {
  static constexpr size_t size = sizeof(int4) / sizeof(ElementType);
  ElementType payload[size]; };
```
Pitfalls: 16B alignment is required, and tail elements are handled separately. Use in training: write optimizer, norm and observation-normalization kernels with this pattern.

### 2. Cache hints (`load128cs/store128cs/store128cg`)
In kernels that read the same row twice (softmax max and sum → output), the output being overwritten is written with `__stcs` so it does not push the input to be read a second time out of L2.

### 3. Fused classifier (`llmc/fused_classifier.cuh`)
- Online softmax (multiply the sum by `exp(old-new)` when the max changes) gets max and sum in one pass.
- The loss is computed only at the target position, and in the same loop `(prob - indicator) * dloss` is overwritten into the logit slot to start backward. No probability tensor (B·T·V) is built.
- Reverse block order: the last output of the preceding lm_head matmul remains in L2, so start there.
- A boundary loop is placed separately in front, removing boundary checks from the main loop.
- Pitfall: a missing `__syncthreads` before overwriting gives an inf loss (a real bug recorded in a comment).

### 4. BF16 stochastic-rounding AdamW (`llmc/adamw.cuh`, `stochastic_rounding`)
The lower 16 bits of the FP32 update are compared with the lower 16 bits of a SquirrelNoise5 hash (thread and block coordinates + step seed) to round up or down. `lerp` with 2 FMAs (`fma(w,end,fma(-w,start,start))`). The FP32 master is kept only at the ZeRO shard size.

### 5. Selective recomputation (`recompute` 0|1|2)
The GELU output (4C wide, the largest) is not stored per layer, but a single buffer is shared and `gelu_forward` is called again in backward. With 2, up to LayerNorm.

### 6. ZeRO-1 + communication stream (`llmc/zero.cuh`)
`ncclGroupStart/End` puts several tensors into one NCCL kernel, `ncclAvg` ReduceScatter, overlapped with computation by a dedicated `nccl_stream` + `cudaStreamWaitEvent`.

### 7. Deterministic reduction, outlier skipping, MFU
- Gradient norm: per-block partial sums → final sum in 1 block (`global_sum_deterministic`).
- `-sl/-sg`: skip the update when the loss or norm exceeds a z-score (`outlier_detector.h`).
- `mfu.h`: prints MFU from a per-GPU theoretical FLOPS table.

### 8. cuBLASLt epilogue (`llmc/matmul.cuh`)
bias and GELU in the GEMM epilogue. Default `gelu_fusion=0` (off).

## Verification and measurement
- `test_gpt2.cu`: compares logits, loss and 10-step loss against the debug state written by PyTorch `train_gpt2.py`.
- `dev/cuda/*.cu`: per-kernel-version CPU reference comparison + block-size sweep time.

## Anti-patterns
- Missing synchronization in the in-place overwrite kernel (3 above).
- On OOM it falls back to managed memory: easy to miss as the cause of slowdown (check log `memory_status`).

## Sources
- https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/cuda_utils.cuh
- https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/fused_classifier.cuh
- https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/adamw.cuh
- https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/zero.cuh
- https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/matmul.cuh
- https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/layernorm.cuh
- https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.cu
- https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/mfu.h
