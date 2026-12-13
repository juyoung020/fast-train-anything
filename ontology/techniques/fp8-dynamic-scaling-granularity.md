# FP8 training dynamic scaling granularity recipes: per-tensor (cuBLAS) (`fp8-dynamic-scaling-granularity`)

- Category: `low-precision-training`
- Bottleneck: `numerical-drift`, `tensor-core-underuse`
- Repositories: 1

Also known as: FP8 training dynamic-scale granularity recipes - per tensor (cuBLAS), per row (CUTLASS rowwise), per row + only the weight gradient in high precision (ROWWISE_WITH_GW_HP)

## Cases

### [pytorch/ao](../../analyses/pytorch__ao.md)

- Evidence: [torchao/float8/config.py · Float8LinearRecipeName / Float8LinearConfig](https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/float8/config.py)
- Effect: claim: Row-wise FP8 training 1.34-1.43x (2k H100); source: README.md; conditions: Figures from the blog link
- Use in training: If accuracy problems appear, raise the granularity in the order per-tensor -> per-row -> high-precision weight gradient
- Pitfalls: round_scales_to_power_of_2 option - round scales down to powers of 2 to remove multiplication rounding error
- Pitfalls: pad_inner_dim - pad the inner dimension for FP8 GEMM alignment (multiples of 16)

```
TENSORWISE = "tensorwise"   # dynamic per-tensor scaling with the cuBLAS tensorwise kernel
ROWWISE = "rowwise"         # dynamic rowwise scaling with the CUTLASS rowwise kernel
#   output_hp = input_fp8_rowwise_dim0 @ weight_t_rowwise_dim1
#   grad_input_hp = grad_output_fp8_rowwise_dim0 @ weight_fp8_tensorwise
ROWWISE_WITH_GW_HP = "rowwise_with_gw_hp"
```

