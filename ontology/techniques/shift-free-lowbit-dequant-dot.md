# Prescale inputs by 1/4, 1/16, 1/64 and multiply masked weight bytes: no bit shifts, zero-point corrected afterward via sum(x)·bias (`shift-free-lowbit-dequant-dot`)

- Category: `quantization`
- Bottleneck: `instruction-throughput`, `memory-bandwidth`
- Repositories: 1

Also known as: Pre-divide the input by 1/4, 1/16 and 1/64 and multiply by weight bytes with only a mask - no bit shifts, with the zero point corrected afterwards by sum(x)·bias

## Cases

### [ml-explore/mlx](../../analyses/ml-explore__mlx.md)

- Evidence: [mlx/backend/metal/kernels/quantized.h · load_vector / qdot](https://github.com/ml-explore/mlx/blob/245dac1470d9179e0de202fb14455556cbe539b4/mlx/backend/metal/kernels/quantized.h)
- Use in training: In low-bit policy inference (decode-style GEMV), push dequantization into two scalar operations outside the dot product to reach the bandwidth limit
- Pitfalls: Pre-scales like 1/64 may lose small-value precision with fp16 inputs (inferred)

```
x_thread[i] = x[i];
x_thread[i + 1] = x[i + 1] / 4.0f;     // 2-bit - the second value comes out 4x larger from w&0x0c
x_thread[i + 2] = x[i + 2] / 16.0f;
...
accum += (x_thread[4*i] * (w[i] & 0x03) + x_thread[4*i+1] * (w[i] & 0x0c) + ...);
return scale * accum + sum * bias;   // affine dequantization moved outside the dot product
```

