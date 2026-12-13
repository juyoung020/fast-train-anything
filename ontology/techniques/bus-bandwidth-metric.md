# Report collective time as bus bandwidth corrected by per-op factors such as 2(n-1)/n for direct comparison with hardware limits (`bus-bandwidth-metric`)

- Category: `measurement`
- Bottleneck: `communication`, `measurement-error`
- Repositories: 1

Also known as: Report collective time as bus bandwidth corrected by per-operation coefficients such as 2(n-1)/n, to compare directly with the hardware ceiling

## Cases

### [NVIDIA/nccl-tests](../../analyses/NVIDIA__nccl-tests.md)

- Evidence: [doc/PERFORMANCE.md · Bus bandwidth](https://github.com/NVIDIA/nccl-tests/blob/826b3e67e00e479cba37196806a5e310bf1adb20/doc/PERFORMANCE.md), [src/all_reduce.cu · AllReduceGetBw](https://github.com/NVIDIA/nccl-tests/blob/826b3e67e00e479cba37196806a5e310bf1adb20/src/all_reduce.cu)
- Use in training: Convert the training loop's gradient-sync time into busbw to see what percent of the PCIe/NVLink ceiling it reaches
- Pitfalls: reduce-scatter and all-gather use coefficient (n-1)/n, broadcast and reduce use 1, and the definition of S (total array size) differs per operation
- Pitfalls: Look at time (latency) for small sizes and busbw for large sizes - do not average across size ranges

```
double baseBw = (double)(count * typesize) / 1.0E9 / sec;
*algBw = baseBw;
double factor = ((double)(2*(nranks - 1)))/((double)nranks);
*busBw = baseBw * factor;
```

