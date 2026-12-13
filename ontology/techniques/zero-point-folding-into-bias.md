# Store scaled_zeros = scale*zero so dequantization is one FMA w*s - sz (`zero-point-folding-into-bias`)

- Category: `quantization`
- Bottleneck: `instruction-throughput`
- Repositories: 3

Also known as: Correct the weight zero point (-8) by multiplying once with the activation block sum (d*sum, ds.y of q8_1) / Fold the input zero-point contribution (lhs_offset x weight row sum) into the bias ahead of time, removing zero-point adds from the inner loop / Store the zero point premultiplied as scaled_zeros = scale*zero so dequantization is a single FMA of w*s - sz

## Cases

### [ARM-software/CMSIS-NN](../../analyses/ARM-software__CMSIS-NN.md)

- Evidence: [Source/NNSupportFunctions/arm_nn_mat_mult_nt_t_s8.c · arm_nn_mat_mult_nt_t_s8 (ARM_MATH_DSP)](https://github.com/ARM-software/CMSIS-NN/blob/f71cc0028b81cfc68e9251368e0fc35d62cf15ff/Source/NNSupportFunctions/arm_nn_mat_mult_nt_t_s8.c)
- Use in training: In int8 policy inference, decompose (x - zx)*W into x*W - zx*sum(W) and precompute the sum
- Pitfalls: Row sums can be precomputed offline if weights are constant (computed per call here)

```
for (int32_t x = 0; x < rhs_cols; ++x) {
    lhs_offset_contribution0 += rhs[x];
    lhs_offset_contribution1 += rhs[x + rhs_cols];
}
lhs_offset_contribution0 *= lhs_offset;
if (bias) lhs_offset_contribution0 += bias[rhs_rows_idx];
int32_t res00 = lhs_offset_contribution0;   // used as accumulator initial value
```

### [ggml-org/llama.cpp](../../analyses/ggml-org__llama.cpp.md)

- Evidence: [ggml/src/ggml-cuda/quantize.cu · quantize_q8_1 (y[ib].ds = make_half2(d, d * sum))](https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cuda/quantize.cu), [ggml/src/ggml-cuda/vecdotq.cuh · vec_dot_q4_0_q8_1_impl](https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cuda/vecdotq.cuh)
- Use in training: For asymmetric quantized GEMM, compute zero point × activation sum during activation quantization to remove zero-point subtraction from the inner loop

```
const int sum = warp_reduce_sum<QK8_1, true>((int) q);
y[ib].ds = make_half2(d, d * sum);
```

### [mit-han-lab/llm-awq](../../analyses/mit-han-lab__llm-awq.md)

- Evidence: [awq/kernels/csrc/quantization_new/gemv/gemv_cuda.cu · gemv_kernel (local_scaled_zeros)](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/kernels/csrc/quantization_new/gemv/gemv_cuda.cu)
- Use in training: Fold constants in advance so the dequantization formula becomes one FMA

