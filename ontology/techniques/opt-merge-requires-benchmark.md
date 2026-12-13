# Optimized kernels merge only with documented measurable benchmark gains; reference kernels are deliberately kept simple (`opt-merge-requires-benchmark`)

- Category: `measurement`
- Bottleneck: `correctness-risk`, `developer-time`
- Repositories: 1

Also known as: Optimized kernels merge only if the docs show a measurable benchmark gain, while reference kernels are deliberately kept simple

## Cases

### [tensorflow/tflite-micro](../../analyses/tensorflow__tflite-micro.md)

- Evidence: [docs/optimized_kernel_implementations.md · High-Level Steps / Why Not Optimize the Portable Reference Kernels](https://github.com/tensorflow/tflite-micro/blob/dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1/docs/optimized_kernel_implementations.md)
- Use in training: Keep training-kernel optimizations only when they show a gain on a fixed benchmark, and keep the simple reference version as the correctness baseline

```
Adding optimized code without any associated benchmarks will need very
strong justification and will most likely not be permitted.
the reference kernel implementations are not performant ... This is by design
```

