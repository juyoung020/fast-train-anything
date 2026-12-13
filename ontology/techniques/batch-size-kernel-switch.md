# Small batch: matvec directly on compressed weights; large (training, prefill): dequantize once then cuBLAS matmul, switched at runtime (`batch-size-kernel-switch`)

- Category: `algo-selection`
- Bottleneck: `compute-bound`, `memory-bandwidth`
- Repositories: 1

Also known as: Runtime automatic switching - direct matvec from compressed weights when the batch is small, dequantize once then cuBLAS matmul when large (training, prefill)

## Cases

### [Vahe1994/AQLM](../../analyses/Vahe1994__AQLM.md)

- Evidence: [inference_lib/src/aqlm/inference_kernels/kernel_selector.py · get_forward_pass_kernel](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/inference_lib/src/aqlm/inference_kernels/kernel_selector.py)
- Use in training: Use the same low-bit weights through different kernel paths for rollout (small batch) and training update (large batch)
- Pitfalls: The optimize_for_training context is deprecated and replaced by runtime automatic selection

```
) == (False, "cuda", 1, 65536, 1) and in_group_size in [8, 16]:
    return torch.ops.aqlm.code1x16_matmat
) == (True, "cuda", 1, 65536, 1) and in_group_size in [8, 16]:
    return torch.ops.aqlm.code1x16_matmat_dequant
```

