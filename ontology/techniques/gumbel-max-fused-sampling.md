# Temperature, min-P and categorical sampling in one pass over logits without softmax (`gumbel-max-fused-sampling`)

- Category: `postprocessing-reduction`
- Bottleneck: `launch-overhead`, `memory-roundtrip`, `postprocessing-cost`
- Repositories: 1

Also known as: Do temperature, min-P and categorical sampling in one pass over the logits with no softmax - argmax(l/T + Gumbel), min-P is l >= max + ln(min_p)

## Cases

### [turboderp-org/exllamav3](../../analyses/turboderp-org__exllamav3.md)

- Evidence: [exllamav3/exllamav3_ext/generator/sampling_fused.cu · fused sampling kernels (mode 0..3)](https://github.com/turboderp-org/exllamav3/blob/896a4f1213ce48138cc5837a6417d41cf5d4bf33/exllamav3/exllamav3_ext/generator/sampling_fused.cu), [exllamav3/exllamav3_ext/generator/gumbel.cu · gumbel_noise_kernel_f16](https://github.com/turboderp-org/exllamav3/blob/896a4f1213ce48138cc5837a6417d41cf5d4bf33/exllamav3/exllamav3_ext/generator/gumbel.cu)
- Use in training: Finish RL-rollout action sampling (discrete actions, tokens) in a single Gumbel-max kernel without softmax or sorting to cut post-processing
- Pitfalls: Ties must pick the lowest index so the same token comes out regardless of block partitioning (determinism)
- Pitfalls: If noise is made by (seed, index) Philox, the fused version and the unfused reference choose the same token

```
//   p_i >= min_p * p_max                    <=>  l_i >= M + ln(min_p),  M = max(l)
//   softmax(l)^(1/T) renormalized           <=>  softmax(l / T)
//   categorical sample from softmax(l / T)  ==   argmax(l_i / T + g_i), g_i ~ Gumbel(0, 1)
```

