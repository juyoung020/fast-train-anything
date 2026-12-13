# In flash attention skip softmax, V load and BMM2 for a KV tile whose max score is below the running row max by a log2 threshold (`skip-softmax-tile-skipping`)

- Category: `sparsity`
- Bottleneck: `compute-bound`, `memory-bandwidth`
- Repositories: 1

Also known as: Inside the flash-attention kernel, if a KV tile's max score is below the running row max by more than a log2 threshold, skip softmax, V load and BMM2 entirely

## Cases

### [NVIDIA/Model-Optimizer](../../analyses/NVIDIA__Model-Optimizer.md)

- Evidence: [modelopt/torch/kernels/sparsity/attention/skip_softmax_helpers.py · _skip_softmax_decision](https://github.com/NVIDIA/Model-Optimizer/blob/2d4efa1e8a8bbc726079cf5e650813f930b66181/modelopt/torch/kernels/sparsity/attention/skip_softmax_helpers.py), [modelopt/torch/sparsity/attention_sparsity/methods/triton_skip_softmax.py · TritonSkipSoftmaxMethod](https://github.com/NVIDIA/Model-Optimizer/blob/2d4efa1e8a8bbc726079cf5e650813f930b66181/modelopt/torch/sparsity/attention_sparsity/methods/triton_skip_softmax.py)
- Use in training: In long-context policy/world-model inference, skip KV tiles with negligible contribution without retraining, cutting memory bandwidth and compute together
- Pitfalls: The threshold must be converted into the kernel's scaled log2 score space (multiply by sm_scale·log2e)
- Pitfalls: Padding rows beyond the sequence must be forced skippable so that the decision uses valid rows only
- Pitfalls: Sparsity-measurement mode uses an atomic_add counter and is slow - turn it on only for calibration

```
can_skip = (tile_row_max < (row_max + skip_threshold_log2)) | (q_pos >= seq_len_q)
# Per-tile: skip entire tile only if ALL valid rows are negligible
skip_tile = tl.min(can_skip.to(tl.int32)) == 1
```

