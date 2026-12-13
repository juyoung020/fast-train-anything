# Quantize each block-matrix row to uint8 scale + int8 values to cut SpMV bandwidth, sharing the encoding function with CPU (`int8-block-quantized-spmv`)

- Category: `quantization`
- Bottleneck: `memory-bandwidth`
- Repositories: 1

Also known as: Quantize block-matrix rows to a per-row scale (uint8) + int8 values to cut SpMV bandwidth, sharing the encoding function with the CPU

## Cases

### [su2code/SU2](../../analyses/su2code__SU2.md)

- Evidence: [Common/src/linear_algebra/CSysMatrixGPU.cu · QuantizeDiagonalBlocksKernel / QuantizedBlockLDU_SpMV_kernel (EncodeQuantRow)](https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/src/linear_algebra/CSysMatrixGPU.cu)
- Use in training: Store preconditioners and surrogate operators where approximation suffices as int8 + row scales to reduce the memory-bandwidth bottleneck
- Pitfalls: Quantized matrices are for preconditioner and approximate-operator use (accuracy loss) - inferred

```
partial += static_cast<int8_t>(packed) * xk[jVar];
partial += static_cast<int8_t>(packed >> 8) * xk[jVar + 1];
```

