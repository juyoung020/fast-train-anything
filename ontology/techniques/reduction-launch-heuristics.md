# Compute reduction block and warp counts from size hints (min 8 elements per thread, up to 32 warps if r>8192) (`reduction-launch-heuristics`)

- Category: `registers-occupancy`
- Bottleneck: `low-occupancy`, `register-pressure`
- Repositories: 1

Also known as: Compute reduction block and warp counts from size hints (at least 8 elements per thread, up to 32 warps if r>8192)

## Cases

### [pytorch/pytorch](../../analyses/pytorch__pytorch.md)

- Evidence: [torch/_inductor/runtime/triton_heuristics.py · triton_config_reduction / _num_warps](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/runtime/triton_heuristics.py)
- Use in training: Use directly as the starting-configuration formula for hand-written reduction kernels
- Pitfalls: register_intensive kernels halve the warp cap

```
if reduction_hint == ReductionHint.INNER:
    # r is contiguous, ensure at least 8 elements per thread
    num_warps = r // 128
else:
    num_warps = total_numel() // 128
max_num_warps = 16 if r <= 8192 else 32
```

