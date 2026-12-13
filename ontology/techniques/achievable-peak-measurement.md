# Use measured achievable matmul TFLOPS (MAMF) and sustained TFLOPS (MSMF) instead of theoretical peak as the MFU denominator (`achievable-peak-measurement`)

- Category: `measurement`
- Bottleneck: `measurement-error`, `tensor-core-underuse`
- Repositories: 1

Also known as: Use measured achievable matmul TFLOPS (MAMF) and sustained TFLOPS (MSMF) instead of the theoretical peak as the MFU denominator

## Cases

### [stas00/ml-engineering](../../analyses/stas00__ml-engineering.md)

- Evidence: [compute/accelerator/benchmarks/mamf-finder.py · benchmark_mm, measure_boost_burst](https://github.com/stas00/ml-engineering/blob/7b17635e552bbdb6625509951bd1f8afc9900676/compute/accelerator/benchmarks/mamf-finder.py), [compute/accelerator/README.md · MAMF/MSMF comparison table](https://github.com/stas00/ml-engineering/blob/7b17635e552bbdb6625509951bd1f8afc9900676/compute/accelerator/README.md)
- Effect: claim: Synchronizing every iteration loses 1.6-19% depending on shape on B200/H200/B300, skewing the ranking toward small shapes; source: compute/accelerator/benchmarks/mamf-finder.py; conditions: measure_boost_burst comment
- Use in training: MFU = measured FLOP/s divided by MSMF is needed to see the remaining headroom correctly
- Pitfalls: A short burst (boost clock) and the power-saturated sustained value differ by 10-17 points - judge training throughput by MSMF
- Pitfalls: If sibling GPUs are busy, values change from power sharing (check siblings_idle)

```
for i in range(total_iterations):
    with torch.no_grad():
        l2_cache.zero_()        # overwrite 256MiB to reset the cache (LLC on AMD)
        C.copy_(C_rand)         # reset the output matrix
        start_events[i].record(); op(); end_events[i].record()
arch.synchronize()              # queue the whole burst and synchronize only once at the end
```

