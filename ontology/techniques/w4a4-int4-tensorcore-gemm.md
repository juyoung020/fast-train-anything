# Quantize activations at runtime to per-token symmetric INT4 with nibble packing, CUTLASS int4b_t tensor-core GEMM (INT32 accumulate) + row/column scale dequant (`w4a4-int4-tensorcore-gemm`)

- Category: `tensor-cores`
- Bottleneck: `compute-bound`, `memory-bandwidth`
- Repositories: 1

Also known as: Quantize activations at run time to per-token symmetric INT4 with nibble packing, then a CUTLASS int4b_t tensor-core GEMM (INT32 accumulation) + row and column scale dequantization

## Cases

### [spcl/QuaRot](../../analyses/spcl__QuaRot.md)

- Evidence: [quarot/kernels/gemm.cu · matmul_host](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/kernels/gemm.cu), [quarot/kernels/quant.cu · sym_quantize_f16_i4_kernel / sym_dequantize_i32_f16_kernel](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/kernels/quant.cu), [quarot/nn/linear.py · Linear4bit.forward](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/nn/linear.py)
- Use in training: Run the GEMMs of large-batch inference (bulk rollout evaluation) on Ampere/Ada with 4-bit integer tensor cores
- Pitfalls: Quantization, GEMM and dequantization are separate kernels, so at small batches launch and memory round trips eat the gain (inferred)
- Pitfalls: INT4 tensor cores were removed from Hopper - a sm80/sm89-only path

```
using Gemm = cutlass::gemm::device::Gemm<cutlass::int4b_t, RowMajor, cutlass::int4b_t, ColumnMajor,
    int32_t, RowMajor, int32_t, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80>;
x = quarot.matmul(x, self.weight)
return quarot.sym_dequant(x, scales_x, self.weight_scales)
```

