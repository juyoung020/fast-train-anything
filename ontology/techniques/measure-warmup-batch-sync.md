# Exclude warm-up, sync before and after the batch (`measure-warmup-batch-sync`)

- Category: `measurement`
- Bottleneck: `host-sync`, `measurement-error`
- Repositories: 21

Also known as: After 10 warmup runs, synchronize only before and after a batch of 100 / After N warmup runs, time the whole repeated region with cudaEvent and average / At least 3 s after warmup, synchronize boundaries, retrim time excluded, best of two runs / Compile residual, JVP, preconditioner setup/apply and Newton step separately, time with block_until_ready, report ns/cell / Exclude 1 warm-up, best of several runs, one-time recording cost reported separately / Exclude warm-up iterations, then time iters x agg_iters in one go and average across ranks / Finish CUDA init first with 1 step+sync, then 20 s warmup, 5 s recording, sync before and after / Measure after compile warmup with a short tspan, and GPU timers synchronize at the end of a section / Measure after warmup, block_until_ready every iteration, warn of JIT if max/min exceeds 10x / Measure only the training section with CUDA events; eval and logging outside the timer / Measure with block_until_ready after warmup / Measurement defaults - warmup time, minimum duration, transfers excluded and separate profile run (so per-layer profiling does not contaminate the main measurement) / Print compile time separately, then measure with timeit.repeat using block_until_ready / Profiler records time after torch sync together with NVML GPU memory and updates CSV rows / Record the first run (including compilation) and repeated runs separately, block_until_ready, and a total-time cap / Steady RTF excluding the first 250 control steps (lazy compile, settling) + 1000-tick window variance / Time async GPU work after warmup with CUDA events or cupyx benchmark, reporting both kernel time and end-to-end latency / Warm up, then measure several times and take the median, including cuda.synchronize / Warmup + replay the graph once -> sync -> batch -> sync, no internal host timers, separate startup/steady state, frames x worlds/s / asv bench (separates short functions, forward, backward, RNN and memory) / tinybench warmup + fixed iterations

## Cases

### [ECLIPSE-AI4Science/gradsolve](../../analyses/ECLIPSE-AI4Science__gradsolve.md)

- Evidence: [benchmarks/README.md · one untimed warm-up, best of several timed calls](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/benchmarks/README.md)
- Use in training: Exclude jit compile time and report one-time setup separately from per-iteration cost.

### [Genesis-Embodied-AI/Genesis](../../analyses/Genesis-Embodied-AI__Genesis.md)

- Evidence: [tests/benchmarks/test_rigid.py · run_benchmark](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/tests/benchmarks/test_rigid.py)
- Effect: claim: before this fix, g1_fall intermittently showed spurious runtime_fps regressions over 50%; source: tests/benchmarks/test_rigid.py; conditions: cluster bench
- Use in training: Absorb cold start (slow steps in the first 5 s) into warmup when measuring training throughput

```
step_fn(); qd.sync()      # keep lazy module load and SASS JIT out of warmup time
... elif time_elapsed > meta.duration_warmup: qd.sync(); time_start = time.time()
runtime_fps = int(num_steps * max(n_envs, 1) / time_elapsed)
```

### [HIPS/autograd](../../analyses/HIPS__autograd.md)

- Evidence: [benchmarks/bench_core.py · time_short_forward_pass / time_short_backward_pass](https://github.com/HIPS/autograd/blob/0d32db035f6f35d10030299379259d4316644d04/benchmarks/bench_core.py), [benchmarks/bench_mem.py · module](https://github.com/HIPS/autograd/blob/0d32db035f6f35d10030299379259d4316644d04/benchmarks/bench_mem.py)
- Use in training: Measure tracing (forward) and backprop overhead separately to see what is slow.
- Pitfalls: measures both old and new APIs via a MASTER_BRANCH switch

### [K-Dense-AI/scientific-agent-skills](../../analyses/K-Dense-AI__scientific-agent-skills.md)

- Evidence: [skills/optimize-for-gpu/SKILL.md · 6. Benchmark GPU code correctly](https://github.com/K-Dense-AI/scientific-agent-skills/blob/06ce43d059369d7e1d7c3dad9f9df57c120f9368/skills/optimize-for-gpu/SKILL.md)
- Use in training: Record warmup, sync and peak memory together in training step benches
- Pitfalls: don't mistake memory held by the memory pool for a leak (nvidia-smi)

```
GPU work is asynchronous, so a CPU timer around an unsynchronized call measures enqueue time.
print(benchmark(gpu_function, (arg1, arg2), n_warmup=10, n_repeat=100))
```

### [KellerJordan/cifar10-airbench](../../analyses/KellerJordan__cifar10-airbench.md)

- Evidence: [airbench94_muon.py · main (start_timer / stop_timer)](https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench94_muon.py)
- Use in training: Report training time separately from eval/log time.

```
def stop_timer():
    ender.record(); torch.cuda.synchronize()
    time_seconds += 1e-3 * starter.elapsed_time(ender)
```

### [NVIDIA/TensorRT](../../analyses/NVIDIA__TensorRT.md)

- Evidence: [samples/trtexecCommon/sampleOptions.cpp · --warmUp / --duration / --includeDataTransfers / --separateProfileRun](https://github.com/NVIDIA/TensorRT/blob/249202464db09fcc17661af1c51a7f9c282e94cd/samples/trtexecCommon/sampleOptions.cpp)
- Use in training: Measure kernel/model speed after excluding transfers, with graph and warmup, and measure training throughput end-to-end separately
- Pitfalls: Figures excluding transfers are smaller than real pipeline latency - get end-to-end latency separately with --includeDataTransfers

```
// Data transfers are now disabled by default (--noDataTransfers behavior).
sample::gLogWarning << "--separateProfileRun is deprecated. Separate profile run is now always enabled. "
```

### [NVIDIA/nccl-tests](../../analyses/NVIDIA__nccl-tests.md)

- Evidence: [src/common.cu · BenchTime (warmup_iters, iters, agg_iters)](https://github.com/NVIDIA/nccl-tests/blob/826b3e67e00e479cba37196806a5e310bf1adb20/src/common.cu)
- Use in training: For communication benchmarks, discard warm-up, time several iterations bundled together, and use the rank average
- Pitfalls: Defaults warmup_iters=1, iters=20 - small messages need more to reduce noise

```
for (int iter = 0; iter < warmup_iters; iter++) ...
for (int iter = 0; iter < iters; iter++) {
  if (agg_iters>1) NCCLCHECK(ncclGroupStart());
  for (int aiter = 0; aiter < agg_iters; aiter++) startColl(...);
  if (agg_iters>1) NCCLCHECK(ncclGroupEnd());
double deltaSec = tim.elapsed()/(iters*agg_iters);
TESTCHECK(Allreduce(args, &deltaSec, average));
```

### [astroautomata/SymTorch](../../analyses/astroautomata__SymTorch.md)

- Evidence: [case_studies/pinn_demo/pinn_timing.py · time_forward_pass](https://github.com/astroautomata/SymTorch/blob/c0a7477cdfb01056fa8833bdf2b04c4ecf7ab1c8/case_studies/pinn_demo/pinn_timing.py)
- Use in training: Use the same method when comparing inference paths.
- Pitfalls: benchmarking/benchmark_symbolicmodel.py conversely calls cuda.synchronize every iteration.

### [breuerpeter/nexus](../../analyses/breuerpeter__nexus.md)

- Evidence: [nexus_uav/_src/core/loop.py · _record_rtf](https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/nexus_uav/_src/core/loop.py), [docs/reference/benchmarking.md · ## What CI measures](https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/docs/reference/benchmarking.md)
- Use in training: Report env throughput as steady values excluding JIT/compile and per-window min/avg/max/sigma
- Pitfalls: Whole-run wall clock is not used as a speed metric (documented)

### [dunnolab/xland-minigrid](../../analyses/dunnolab__xland-minigrid.md)

- Evidence: [scripts/benchmark_xland.py · timeit_benchmark](https://github.com/dunnolab/xland-minigrid/blob/0d306d1414dcb6e451358d94e7d9a91879462ee1/scripts/benchmark_xland.py)
- Use in training: Measure JAX env throughput excluding the first (compile) call, with block_until_ready on results to wait out async dispatch

```
benchmark_fn().state.grid.block_until_ready()
print(f"Compilation time: {time.time() - t}")
times = timeit.repeat(lambda: benchmark_fn().state.grid.block_until_ready(), ...)
```

### [giovannicatalani/jax-rans](../../analyses/giovannicatalani__jax-rans.md)

- Evidence: [scripts/benchmark.py · benchmark (block_until_ready, --batches)](https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/scripts/benchmark.py)
- Use in training: Report per-component step time excluding compile and including sync, plus per-entity time (ns/env).

### [haosulab/ManiSkill](../../analyses/haosulab__ManiSkill.md)

- Evidence: [mani_skill/examples/benchmarking/profiling.py · Profiler](https://github.com/haosulab/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/examples/benchmarking/profiling.py)
- Use in training: Report throughput and GPU memory together (to judge replay buffer headroom)

### [juyoung020/jsbsim-f16-cuda](../../analyses/juyoung020__jsbsim-f16-cuda.md)

- Evidence: [examples/bench.py · rate](https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/examples/bench.py), [docs/benchmarks.md · Conditions](https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/docs/benchmarks.md)
- Use in training: Measure sim throughput in fixed units (aircraft-frames/s), excluding warmup, with sync boundaries, and exclude abnormal work like resets.
- Pitfalls: Multi-process CPU JSBSim must start simultaneously via a barrier to be fair

### [kyegomez/OpenMythos](../../analyses/kyegomez__OpenMythos.md)

- Evidence: [tests/bench_vs_transformer.py · time_fn](https://github.com/kyegomez/OpenMythos/blob/155430a88d2a98322fc4c79b2a067792c3c9579a/tests/bench_vs_transformer.py)
- Use in training: Basic pattern for timing GPU training steps.
- Pitfalls: Actual calls use only warmup=1, trials=3

```
def time_fn(fn, device, warmup: int = 2, trials: int = 5) -> float:
    """Returns median wall-clock seconds over `trials` after `warmup` runs."""
```

### [learnsyslab/crazyflow](../../analyses/learnsyslab__crazyflow.md)

- Evidence: [benchmark/main.py · analyze_timings / profile_step](https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/benchmark/main.py)
- Use in training: Auto-detect compile contamination in benchmarks from timing variance.
- Pitfalls: Syncing every iteration leaves async dispatch gains out of the measurement

```
if tmax / tmin > 10:
    print("Warning: Fn time varies by more than 10x. Is JIT compiling during the benchmark?")
fps = n_frames / total_time
```

### [leimao/CUDA-GEMM-Optimization](../../analyses/leimao__CUDA-GEMM-Optimization.md)

- Evidence: [include/profile_utils.cuh · measure_performance (num_warmups, num_repeats)](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/include/profile_utils.cuh)
- Use in training: Basic pattern for step timing

```
for (size_t i{0}; i < num_warmups; ++i) bound_function(stream);
CHECK_CUDA_ERROR(cudaEventRecord(start, stream));
for (size_t i{0}; i < num_repeats; ++i) bound_function(stream);
CHECK_CUDA_ERROR(cudaEventRecord(stop, stream));
```

### [newton-physics/newton](../../analyses/newton-physics__newton.md)

- Evidence: [docs/guide/performance.rst · Time the workload](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/docs/guide/performance.rst)
- Use in training: Standard procedure for throughput measurement
- Pitfalls: The example's --benchmark syncs every frame so it cannot be compared directly (stated in the docs)

### [pnkraemer/probdiffeq](../../analyses/pnkraemer__probdiffeq.md)

- Evidence: [probdiffeq/util/benchmark_util.py · workprec (work_first_run, num_timing_calls, time_max_sec)](https://github.com/pnkraemer/probdiffeq/blob/95113e29514a430c53dbb4c7dd66633b1fcaef66/probdiffeq/util/benchmark_util.py)
- Use in training: When measuring a jit-based training step, separate compile time and synchronize async dispatch

### [tayalmanan28/MuJoCo-Tutorial](../../analyses/tayalmanan28__MuJoCo-Tutorial.md)

- Evidence: [tutorial/07_mjx.ipynb · mjx_data.qpos.block_until_ready()  # wait for GPU](https://github.com/tayalmanan28/MuJoCo-Tutorial/blob/7cb080d2e68194576275880c825a4cea79b426e7/tutorial/07_mjx.ipynb)
- Use in training: When timing asynchronous JAX execution, exclude first compilation + synchronize at the end

### [toeverything/AFFiNE](../../analyses/toeverything__AFFiNE.md)

- Evidence: [packages/backend/native/benchmark/index.js · new Bench({ iterations: 100, warmup: true })](https://github.com/toeverything/AFFiNE/blob/6de1c7336e00f563cd35607ba5f213035ed6bda2/packages/backend/native/benchmark/index.js)
- Use in training: Always exclude warmup in JIT-language benchmarks.

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- Evidence: [benchmark/CUDA/run.jl · tspan = (0.0, 1e-14) warm-up](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/benchmark/CUDA/run.jl), [docs/src/heterogeneous.md · Timings on GPUs — synchronizes the GPU at the end of timed sections](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/docs/src/heterogeneous.md)
- Use in training: Do profile-section synchronization only in measurement builds and turn it off in real training
- Pitfalls: In production runs, timer synchronization is overhead - turn it off with disable_timer!

