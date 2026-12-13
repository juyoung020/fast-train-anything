# Invalidate device caches (invalidate_caches) before measuring candidate kernels to prevent optimistic results from data left in L2 (`l2-flush-before-timing`)

- Category: `measurement`
- Bottleneck: `cache-miss`, `measurement-error`
- Repositories: 3

Also known as: Cold-cache time measurement that clears the cache by memset of the L2 size before every sample / Flush the L2 cache every iteration + decide warmup/repeat counts from an estimated time + report quantiles / Invalidate the device cache (invalidate_caches) before measuring candidate kernels to prevent optimistic measurement from data remaining in L2

## Cases

### [NVIDIA/nvbench](../../analyses/NVIDIA__nvbench.md)

- Evidence: [nvbench/detail/l2flush.cuh · l2flush::flush](https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/l2flush.cuh), [nvbench/detail/measure_cold.cu · measure_cold_base](https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/measure_cold.cu)
- Use in training: In env-step and reward kernel benchmarks, measure both cold and hot and use the one matching the real loop
- Pitfalls: Repeatedly running inputs smaller than L2 gives L2 hits, so bandwidth seems to exceed the HBM limit
- Pitfalls: If data stays in L2 in the real training loop, hot measurement is more realistic

```
NVBENCH_CUDA_CALL(cudaDeviceGetAttribute(&m_l2_size, cudaDevAttrL2CacheSize, dev_id));
NVBENCH_CUDA_CALL(cudaMalloc(&buffer, static_cast<std::size_t>(m_l2_size)));
...
cudaMemsetAsync(m_l2_buffer, 0, static_cast<std::size_t>(m_l2_size), stream);
```

### [tinygrad/tinygrad](../../analyses/tinygrad__tinygrad.md)

- Evidence: [tinygrad/codegen/opt/search.py · _time_program (clear_l2)](https://github.com/tinygrad/tinygrad/blob/2fd7d3f80f6e58c9a7c04510e8c499c2cb12305d/tinygrad/codegen/opt/search.py)
- Use in training: When comparing small-buffer kernels, erase the L2-hit effect of repeated measurement before comparing
- Pitfalls: If inputs do remain in L2 in a real training loop, it is pessimistic instead - choose to match the usage

```
tms, timer = [], time_call(call, var_vals, timeout=timeout, clear_l2=clear_l2)
if early_stop is not None and early_stop < min(tms): break
```

### [triton-lang/triton](../../analyses/triton-lang__triton.md)

- Evidence: [python/triton/testing.py · do_bench / do_bench_cudagraph](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/triton/testing.py)
- Use in training: Do kernel A/B comparison with L2 flush + quantiles (0.2, 0.5, 0.8), and measure short kernels with CUDA Graph repetition
- Pitfalls: Without flushing L2, small inputs give fake speeds beyond HBM bandwidth
- Pitfalls: Short kernels mix in launch cost so use do_bench_cudagraph (unrolled n_repeat times into a graph)

```
estimate_ms = start_event.elapsed_time(end_event) / 5
n_warmup = max(1, int(warmup / estimate_ms)); n_repeat = max(1, int(rep / estimate_ms))
for i in range(n_repeat):
    runtime.driver.active.clear_cache(cache)   # we clear the L2 cache before each run
    start_event[i].record(); fn(); end_event[i].record()
```

