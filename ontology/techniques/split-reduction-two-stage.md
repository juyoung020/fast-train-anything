# Accumulate gradient column sums into GROUP_SIZE_M partial buffers under locks (atomic_cas), then a second kernel for the final sum (`split-reduction-two-stage`)

- Category: `kernel-structure`
- Bottleneck: `communication`, `load-imbalance`, `lock-contention`, `low-occupancy`, `memory-bandwidth`
- Repositories: 4

Also known as: Accumulate gradient column sums into GROUP_SIZE_M partial buffers under a lock (atomic_cas), then a final sum with a 2-stage kernel / For small batches (1 row) with a long axis (128256 vocab), split one row across multiple blocks for reduction (split-N) / RMSNorm backward dW as per-program partial sums over SM count (rows_per_program), then summed / Split a long reduction with few outputs into two stages (partial sums -> final sum) to fill the SMs

## Cases

### [gau-nernst/learn-cuda](../../analyses/gau-nernst__learn-cuda.md)

- Evidence: [04_softmax/README.md · Naive softmax (split) M=1 N=128256](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/04_softmax/README.md)
- Effect: claim: PyTorch 31.74 us → 11.26 us (2.8x); source: 04_softmax/README.md; conditions: M=1, N=128256
- Use in training: Split one row across multiple SMs for batch-1 inference and large action-space softmax
- Pitfalls: At M=8192 split is 2x slower — do not split when rows fill the SMs
- Pitfalls: Online softmax + split needs slow atomicCAS
- Pitfalls: Initialize max to -FLT_MAX instead of -INFINITY (avoids NaN)
- Pitfalls: Implement FP32 atomic max via sign-aware int atomicMax

### [linkedin/Liger-Kernel](../../analyses/linkedin__Liger-Kernel.md)

- Evidence: [src/liger_kernel/ops/rms_norm.py · _rms_norm_backward_kernel (rows_per_program, sm_count)](https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/src/liger_kernel/ops/rms_norm.py)
- Use in training: Deterministic reduction without atomics - SM-count partial sums -> small final sum

```
sm_count = torch.cuda.get_device_properties(X.device).multi_processor_count
row_start = row_block_id * rows_per_program
tl.store(dW_ptr + row_block_id * dW_row_stride + col_offsets, dW_row, mask=mask)
# _dW.sum(dim=0) on host
```

### [pytorch/pytorch](../../analyses/pytorch__pytorch.md)

- Evidence: [torch/_inductor/config.py · split_reductions / triton.cooperative_reductions / split_reductions_as_grid](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/config.py)
- Use in training: Do single-output reductions such as the full-batch loss sum and gradient norm with two stages or cooperative reduction
- Pitfalls: The reduction order changes so results differ bitwise (variance and gradient-norm reproducibility)
- Pitfalls: Half/bf16 variance uses two-step or Welford depending on size (use_two_step_variance_threshold 32768) - training gradients are sensitive to accumulation order

```
split_reductions = os.getenv("TORCHINDUCTOR_SPLIT_REDUCTIONS", "1") == "1"
# For small output size reductions uses cross thread-block synchronization to gain more parallelism
cooperative_reductions = (...)
```

### [triton-lang/triton](../../analyses/triton-lang__triton.md)

- Evidence: [python/tutorials/05-layer-norm.py · _layer_norm_bwd_dx_fused / _layer_norm_bwd_dwdb](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/05-layer-norm.py)
- Use in training: When gathering parameter gradients along the batch axis, use group partial sums + a final reduction instead of global atomic contention
- Pitfalls: Lock order is nondeterministic so the FP sum order differs between runs (breaks bit reproducibility)

```
lock_id = row % GROUP_SIZE_M
while tl.atomic_cas(Lock, 0, 1) == 1: pass
... partial_dw += tl.load(DW) ...
tl.atomic_xchg(Lock, 0)
```

