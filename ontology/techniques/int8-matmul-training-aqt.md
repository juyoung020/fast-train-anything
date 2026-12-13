# Quantized einsum: int8 operands via lax.dot_general(preferred_element_type=int32) (`int8-matmul-training-aqt`)

- Category: `low-precision-training`
- Bottleneck: `compute-bound`, `tensor-core-underuse`
- Repositories: 1

Also known as: Quantized einsum: lax.dot_general on int8 operands (preferred_element_type=int32), mismatched int dtypes unified to the least common type (prevents auto int32 promotion), optional int8 gradients

## Cases

### [google/praxis](../../analyses/google__praxis.md)

- Evidence: [praxis/layers/quantization/operations.py · dot_general_int, custom_einsum, aqt_einsum](https://github.com/google/praxis/blob/ed80fc4dae7dcbbd243c45ca971064cca8c949b6/praxis/layers/quantization/operations.py)
- Use in training: Use int8 MXU 2x throughput (v5e/v6e) for training

```
# XLA will automatically cast operands with non-matching dtypes up to
# int32, which is often suboptimal.
```

