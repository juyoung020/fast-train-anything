# Stop sampling at 0.5% relative stddev or when noise stabilizes (window 64) and the entropy slope converges (`noise-convergence-stopping`)

- Category: `measurement`
- Bottleneck: `measurement-error`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Stop sampling at relative standard deviation 0.5%, noise stabilization (window 64) or entropy-slope convergence

## Cases

### [NVIDIA/nvbench](../../analyses/NVIDIA__nvbench.md)

- Evidence: [nvbench/detail/stdrel_criterion.cxx · stdrel_criterion::do_is_finished](https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/stdrel_criterion.cxx), [nvbench/detail/entropy_criterion.cxx · entropy_criterion::do_add_measurement](https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/entropy_criterion.cxx)
- Use in training: Time training-step benchmarks 'until noise converges' instead of a fixed iteration count to get both time and confidence
- Pitfalls: Inherently noisy benchmarks never reach 0.5%, so they end through the noise-stabilization check
- Pitfalls: Does not stop if the minimum measurement time is under 0.5 s

```
{{"max-noise", 0.005}, // 0.5% stdrel
 {"min-time", 0.5}}    // 0.5 seconds
// End even if noise is above target when the last 64 noise values stabilize
entropy_criterion: {"max-angle", 0.048}, {"min-r2", 0.36}
// Sorted-vector lower_bound frequency table - about 3x faster than unordered_map
```

