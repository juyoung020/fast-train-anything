# Residual add + bias + LayerNorm in one kernel (`fused-residual-layernorm-single-pass`)

- Category: `kernel-fusion`
- Bottleneck: `launch-overhead`, `memory-bandwidth`, `memory-roundtrip`
- Repositories: 1

Also known as: Residual add + bias + LayerNorm in one kernel - each thread loads VPT elements into registers with vector copies, and one BlockReduce of the (sum, sum of squares) pair gives mean and variance

## Cases

### [NVIDIA/TensorRT](../../analyses/NVIDIA__TensorRT.md)

- Evidence: [plugin/skipLayerNormPlugin/skipLayerNormKernel.cu · skipln_vec / skiplnDQQ](https://github.com/NVIDIA/TensorRT/blob/249202464db09fcc17661af1c51a7f9c282e94cd/plugin/skipLayerNormPlugin/skipLayerNormKernel.cu)
- Use in training: Fuse the policy-network residual-block Add+LayerNorm into one kernel - when hand-writing, one (sum, sum of squares) reduction needs a single sync
- Pitfalls: Single-pass E[x²]-E[x]² risks cancellation error in fp16 - multiply by 1/ld first to reduce the range
- Pitfalls: Row length = TPB×VPT fixed (compile-time constant) - other hidden sizes need separate instances
- Pitfalls: The int8 version sums in half2 (skiplnDQQ) - accepts precision loss

```
copy<sizeof(T) * VPT>(&input[idx], inLocal);
copy<sizeof(T) * VPT>(&skip[idx], skipLocal);
for (int32_t it = 0; it < VPT; it++) {
    inLocal[it] += skipLocal[it]; if (hasBias) inLocal[it] += biasLocal[it];
    const T tmp = rld * inLocal[it]; local += tmp; local2 += tmp * inLocal[it]; }
auto const sumKV = BlockReduce(tempStorage).Reduce(kvp<T>(local, local2), ...);
rsigma = rsqrt(sumKV.value - mu * mu + epsilon);
```

