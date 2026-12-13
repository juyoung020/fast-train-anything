# Each thread accumulates multiple elements first, then tree reduction (thread coarsening) (`thread-coarsening`)

- Category: `kernel-structure`
- Bottleneck: `instruction-throughput`, `thread-oversubscription`
- Repositories: 2

Also known as: Each thread accumulates several elements first, then tree reduction (thread coarsening) / Each thread first accumulates COARSE_FACTOR elements, then block reduction

## Cases

### [gau-nernst/learn-cuda](../../analyses/gau-nernst__learn-cuda.md)

- Evidence: [03_sum/README.md · v3 (thread coarsening)](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/03_sum/README.md)
- Effect: claim: 26.05 → 15.36 us (64% → 106% vs PyTorch); source: 03_sum/README.md; conditions: 4070Ti SUPER, M=64 N=32000
- Use in training: Reduce block count and increase per-thread work in reward/advantage normalization reductions
- Pitfalls: Subsequent warp shuffle, cooperative groups and vector loads add only 1-2%

### [gpu-mode/lectures](../../analyses/gpu-mode__lectures.md)

- Evidence: [lecture_009/reduce_coarsening.cu · CoarsenedReduction](https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_009/reduce_coarsening.cu), [lecture_008/coarsening.cu · VecAddCoarsened](https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_008/coarsening.cu)
- Use in training: Reduce block count and __syncthreads calls in return/advantage reductions
- Pitfalls: coarsening has little effect on memory-bound kernels like vecadd; it helps when there is sync cost, as in reductions

```
for (unsigned int tile = 0; tile < COARSE_FACTOR; ++tile) {
    unsigned int index = i + tile * blockDim.x;
    if (index < size) sum += input[index];
}
input_s[t] = sum; __syncthreads();
```

