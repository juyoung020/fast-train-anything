# Show that float addition order and atomicAdd change reduction results to set determinism and precision policy (`reduction-order-nondeterminism`)

- Category: `verification`
- Bottleneck: `correctness-risk`, `numerical-drift`
- Repositories: 1

Also known as: Show that float addition order and atomicAdd change reduction results, to set determinism/precision policy

## Cases

### [gpu-mode/lectures](../../analyses/gpu-mode__lectures.md)

- Evidence: [lecture_009/nondeterminism.py · sum(numbers) vs sum(reversed(numbers))](https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_009/nondeterminism.py), [lecture_009/accuracy.py · 1000 + 1e-3 in fp32 vs fp16](https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_009/accuracy.py)
- Use in training: Reduce rewards/losses with a fixed-order tree and fp32 accumulation; a prerequisite for reproducibility tests
- Pitfalls: atomicAdd final sum (reduce_coarsening.cu) has different order per run, breaking bitwise determinism
- Pitfalls: fp16 accumulation: 1000+0.001 = 1000

```
numbers = [1e-20] * 10 + [1e20, -1e20]
# 0.0 9.999999999999997e-20
print(sum(numbers), sum(reversed(numbers)))
```

