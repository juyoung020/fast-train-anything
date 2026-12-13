# Retry eigh in fp64 only on failure (`eigh-fp64-fallback`)

- Category: `precision`
- Bottleneck: `fp64-throughput`, `numerical-drift`
- Repositories: 1

Also known as: Retry in fp64 only when eigh fails

## Cases

### [NVIDIA-NeMo/Emerging-Optimizers](../../analyses/NVIDIA-NeMo__Emerging-Optimizers.md)

- Evidence: [emerging_optimizers/utils/eig.py · eigh_with_fallback](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/utils/eig.py)
- Use in training: Fast fp32 normally, expensive fp64 only on numerical failure.
- Pitfalls: On resuming from a bf16 training checkpoint, fp32 optimizer state gets cast to the parameter dtype (bf16) - preserve_state_dtype_on_load (README)

