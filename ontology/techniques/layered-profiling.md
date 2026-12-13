# Wall clock → Nsight Systems → Nsight Compute (`layered-profiling`)

- Category: `diagnose`
- Bottleneck: `developer-time`, `gpu-idle`, `host-sync`, `measurement-error`, `pcie-transfer`, `python-overhead`
- Repositories: 12

Also known as: Accumulate linear-system setup/solve times, factorization count and linear iteration count in the Newton history / Find system bottlenecks and hot kernels with nsys, then analyze only that kernel with ncu / Function decorators for NVTX ranges (@nvtxp) and MPI-reduced channel timers (@cr, call count, min, max, sum) / Instrument solver substages with START_PROFILER/STOP_PROFILER macros / Mark NVTX ranges and find sync and idle gaps on the nsys timeline / Per-section timers in the actor loop (inference, device_to_host, env_step, storage, prepare_data, queue_put) / Profile CUDA extension kernels in order PyTorch profiler → nsys → ncu / Run real workloads under the language's own profiler for inclusive-time ranking, callers, call counts and advice on 'move together / batch' / Verify overlap with traces from real configs (EP64 TP1 4K training, EP32 prefill, EP128 decode) / Wall clock -> Nsight Systems (GPU gaps) -> Nsight Compute (--graph-profiling node), separating whole-graph tracing from node tracing / cuda-trace — run an nvcc-scanned app under nsys profile --trace=cuda,nvtx to capture kernel, copy and CUDA API activity for original and current / torch.profiler + record_function region markers

## Cases

### [ArnauMiro/pyLowOrder](../../analyses/ArnauMiro__pyLowOrder.md)

- Evidence: [pyLOM/utils/nvtxp.py · nvtxp](https://github.com/ArnauMiro/pyLowOrder/blob/613ffcfb78cf0661c4c8d73ae6b0d643d658a09c/pyLOM/utils/nvtxp.py), [pyLOM/utils/cr.py · channel (tmax, tmin, tsum, nop), mpi_reduce](https://github.com/ArnauMiro/pyLowOrder/blob/613ffcfb78cf0661c4c8d73ae6b0d643d658a09c/pyLOM/utils/cr.py)
- Use in training: Attach one decorator per training-loop stage to get both an Nsight timeline and per-rank min/max times
- Pitfalls: Decorators are no-ops without nvtx

### [EL4CTEO/fast-anything](../../analyses/EL4CTEO__fast-anything.md)

- Evidence: [src/cuda.rs · capture](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/cuda.rs)
- Use in training: Keep GPU kernel/memcpy/sync timelines of the training loop before and after optimization
- Pitfalls: only saves reports, no automatic analysis or comparison

### [EdanToledo/Stoix](../../analyses/EdanToledo__Stoix.md)

- Evidence: [stoix/systems/ppo/sebulba/ff_ppo.py · timer.time("inference_time") etc.](https://github.com/EdanToledo/Stoix/blob/8fff19c94a478c1e1ff75fbf10396d488aa25d70/stoix/systems/ppo/sebulba/ff_ppo.py)
- Use in training: In async pipelines, first find the bottleneck stage with section timers
- Pitfalls: np.asarray waits for async inference, so inference time may show up in device_to_host_time rather than inference_time (inferred)

```
with timer.time("device_to_host_time"):
    cpu_action = np.asarray(a_tm1)
with timer.time("env_step_time"):
    timestep = envs.step(cpu_action)
```

### [Infatoshi/cuda-course](../../analyses/Infatoshi__cuda-course.md)

- Evidence: [05_Writing_your_First_Kernels/03 Profiling/README.md · start with Nsight Systems ... then use Nsight Compute](https://github.com/Infatoshi/cuda-course/blob/79681bfd003d403170dd93c0436c6f2a45cb390f/05_Writing_your_First_Kernels/03 Profiling/README.md)
- Use in training: Profiling order for the training loop
- Pitfalls: nvprof is deprecated — use nsys/ncu

### [NVIDIA/accelerated-computing-hub](../../analyses/NVIDIA__accelerated-computing-hub.md)

- Evidence: [tutorials/cuda-cpp/notebooks/02.02-Asynchrony/Solutions/nvtx.cpp · nvtx3 range](https://github.com/NVIDIA/accelerated-computing-hub/blob/bb3d1dbc6bda28922afe3a4dfe56b75b23df7857/tutorials/cuda-cpp/notebooks/02.02-Asynchrony/Solutions/nvtx.cpp)
- Use in training: Add NVTX to training-loop stages (rollout, GAE, update, logging) to see GPU idle gaps

### [WIAS-PDELib/VoronoiFVM.jl](../../analyses/WIAS-PDELib__VoronoiFVM.jl.md)

- Evidence: [src/vfvm_linsolve.jl · nlhistory.tlinsolve_setup / nlhistory.nlu](https://github.com/WIAS-PDELib/VoronoiFVM.jl/blob/0e89c506fe5e16a9313599b26735a85ffc9e140e/src/vfvm_linsolve.jl)
- Use in training: Always record factorization, assembly and solve times in solver-based environments.

### [deepseek-ai/profile-data](../../analyses/deepseek-ai__profile-data.md)

- Evidence: [train.json · One DualPipe chunk pair (4 MoE layers)](https://github.com/deepseek-ai/profile-data/blob/449602428a1b023acb8a505d4f34fef536535db6/train.json)
- Use in training: Capture traces of your own training loop the same way to inspect communication overlap.
- Pitfalls: Excludes PP communication and simulates balanced routing, so more optimistic than reality.

### [erkamyaman/rust-anything](../../analyses/erkamyaman__rust-anything.md)

- Evidence: [src/profile.rs · profile (MCP tool profile)](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/profile.rs), [src/profile_hotpath.rs · hot path selection](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/profile_hotpath.rs)
- Use in training: Only port hotspots outside the GPU in the training loop (Python env step, reward, logging) after selecting them by measurement
- Pitfalls: Already-compiled code (numba @njit, Cython, jax.jit) gains little from Rust — flagged separately as 'Already compiled'
- Pitfalls: C, Kotlin, PHP, C#, PowerShell, Swift lack profile support (points to perf etc.)

### [gpu-mode/lectures](../../analyses/gpu-mode__lectures.md)

- Evidence: [lecture_001/pt_profiler.py · torch.profiler](https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_001/pt_profiler.py), [lecture_001/nsys_square.py · nsys target](https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_001/nsys_square.py), [lecture_008/README.md · nvcc -o benchmark file.cu; ncu benchmark](https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_008/README.md)
- Use in training: Break down the training step with the torch profiler first, then ncu only hot kernels

### [llnl/professor](../../analyses/llnl__professor.md)

- Evidence: [src/professor/mltrainer.py · main (profile, record_function("optimizer_step"))](https://github.com/llnl/professor/blob/975725b04c3bfe1233cfe448ef41852bc36ec8d0/src/professor/mltrainer.py)
- Use in training: Split the training step into epoch_setup/optimizer_step/other_losses to see what is slow.

### [loco-3d/crocoddyl](../../analyses/loco-3d__crocoddyl.md)

- Evidence: [include/crocoddyl/core/solvers/fddp.hxx · START_PROFILER("SolverFDDP::Quu_cholesky")](https://github.com/loco-3d/crocoddyl/blob/4d12efc344344d2bcfc8a9ffdd67df4b1afea70d/include/crocoddyl/core/solvers/fddp.hxx)
- Use in training: Always instrument training-step substages (observation, reward, backprop) as named regions.

### [newton-physics/newton](../../analyses/newton-physics__newton.md)

- Evidence: [docs/guide/performance.rst · Profile the timeline / Profile a kernel](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/docs/guide/performance.rst)
- Use in training: Find GPU idle intervals first and dig deep only into expensive kernels
- Pitfalls: Per-node tracing has overhead per node - do not mix with tracing for total time

