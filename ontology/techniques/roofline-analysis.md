# Kernel time = first read (DRAM) + re-reads (L2 2.5x, L1 8x by cache size) + writes, assuming 95% overlap with compute + 1µs launch (`roofline-analysis`)

- Category: `diagnose`
- Bottleneck: `communication`, `compute-bound`, `launch-overhead`, `measurement-error`, `memory-bandwidth`
- Repositories: 6

Also known as: Compare FLOP/byte ratio with the GPU ratio (using throttled clock) to classify compute- vs memory-bound, then pick the design direction / Compute per-kernel roofline position from the profile's useful FLOP and byte sums / Judge compute/memory/comm bound by arithmetic intensity (FLOPs/byte) vs hardware critical intensity; critical batch = C/W / Judge the performance ceiling and the bottleneck level as the minimum of per-cache-level arithmetic intensity x bandwidth and the compute peak / Kernel time = first read (DRAM) + re-reads (L2 2.5x and L1 8x depending on cache size) + writes, assuming 95% overlap with compute time + 1us launch / Plot measured GFLOP/s and GB/s across arithmetic intensities to build an empirical roofline (bandwidth roof, compute roof, ridge point)

## Cases

### [RRZE-HPC/kerncraft](../../analyses/RRZE-HPC__kerncraft.md)

- Evidence: [kerncraft/models/roofline.py · Roofline.analyze (mem bottlenecks, bottleneck level)](https://github.com/RRZE-HPC/kerncraft/blob/66433e629256bb3d0550a630de77ff23e2257006/kerncraft/models/roofline.py)
- Use in training: Count bytes/ops of env and reward kernels to decide which memory level is the ceiling
- Pitfalls: Bandwidth must be a measured value (likwid-bench kernel) put in the machine model

### [deepseek-ai/FlashMLA](../../analyses/deepseek-ai__FlashMLA.md)

- Evidence: [docs/20250422-new-kernel-deep-dive.md · A Theoretical Analysis of the MLA Algorithm](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/docs/20250422-new-kernel-deep-dive.md)
- Use in training: Before optimizing training kernels, compute arithmetic intensity to decide between Tensor Core overlap (compute-bound) and memory reduction (memory-bound)
- Pitfalls: Use the rating at the actual throttled clock, not the nominal rating, or the classification is wrong

```
practical peak FLOPs drops to ~865 TFlops (throttling ~1600 MHz)
when h_q*s_q >= 1/2 * 865/3.35 = 128, the kernel is compute-bound
```

### [ekondis/mixbench](../../analyses/ekondis__mixbench.md)

- Evidence: [mixbench-cuda/mix_kernels_cuda.cu · benchmark_func, runbench](https://github.com/ekondis/mixbench/blob/e08a88bd367a1309f0c052dbfa40f02e659f49d2/mixbench-cuda/mix_kernels_cuda.cu)
- Use in training: Knowing the target GPU's measured ridge point (FLOP/B) lets you classify env/reward kernels as memory- or compute-bound from byte and op counts
- Pitfalls: Uses granularity independent chains so register dependency chains (tmps[j] = mad(tmps[j],...)) do not become latency-bound as iterations grow

### [jax-ml/scaling-book](../../analyses/jax-ml__scaling-book.md)

- Evidence: [roofline.md · Arithmetic Intensity definition / Intensity(matmul) = BDF/(BD+DF+BF)](https://github.com/jax-ml/scaling-book/blob/173fb0851d7e654872f0327aff2e17607cf24106/roofline.md), [inference.md · B_crit = C / W_hbm · (bits per param / bits per activation)](https://github.com/jax-ml/scaling-book/blob/173fb0851d7e654872f0327aff2e17607cf24106/inference.md), [https://horace.io/brrr_intro.html · three regimes: compute / memory bandwidth / overhead](https://horace.io/brrr_intro.html)
- Use in training: If the batch (tokens/states) of RL policy updates or rollout inference is below the critical batch, growing the batch and fusion come before GEMM tuning
- Pitfalls: TPU v5e bf16 critical 240, H100 ~280 tokens (inference.md) — batch is token count, not sequence count
- Pitfalls: int8 weights + bf16 compute halves the critical batch (120)
- Pitfalls: Per-batch distinct weights (BDF reads) fix intensity ≈ 2 → always memory-bound
- Pitfalls: Dot products run on the VPU and must not be compared to the MXU threshold

```
Intensity(matmul) = 2BDF / (2BD + 2DF + 2BF) = BDF / (BD + DF + BF)
Intensity(matmul) > Intensity(TPU) ⟹ B > 1.97e14 / 8.20e11 = 240
```

### [openxla/xla](../../analyses/openxla__xla.md)

- Evidence: [xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model_base.cc · ReadTimeWithDRAMHeuristic / CombineComputeAndMemoryAccessTime](https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model_base.cc), [xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model_base.h · kL2CacheSpeedup / kL1CacheSpeedup / kMemoryComputeParallelism / kKernelLaunchOverhead](https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model_base.h)
- Use in training: For hand-written sim and training kernels, first estimate from bytes and FLOPs alone whether they are memory- or compute-bound and then confirm with a profiler
- Pitfalls: Uncoalesced reads cut bandwidth through hbm_bandwidth_utilization_rate - coalescing_analysis.cc estimates the transaction count from the indexing map

```
if (n_bytes_net < gpu_device_info.l2_cache_size()) {
  rest_bandwidth *= kL2CacheSpeedup;   // 2.5
  if (n_bytes_net < l1_cache_size_per_SM() * core_count())
    rest_bandwidth *= kL1CacheSpeedup; // 8
}
return compute_time + memory_access_time -
       std::min(compute_time, memory_access_time) * kMemoryComputeParallelism; // 0.95
```

### [triton-lang/triton](../../analyses/triton-lang__triton.md)

- Evidence: [python/triton_kernels/triton_kernels/roofline.py · parse_profile / compute_roofline](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/triton_kernels/triton_kernels/roofline.py)
- Use in training: Print arithmetic intensity and achieved FLOP/s and GB/s per training-step kernel to classify memory-bound versus compute-bound bottlenecks
- Pitfalls: The denominator time must include auxiliary kernels so achieved rate is not overestimated

```
bytes = int(useful["bytes"].sum())
flops = int(sum(useful[[c for c in ["flops8", "flops16"] if c in useful.columns]].sum()))
time_ns = allops["time (ns)"].sum()      # time includes even 'non-useful' operations
```

