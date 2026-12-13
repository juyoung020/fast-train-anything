# Split physics vs total time, compute the Amdahl bound (`amdahl-split-timing`)

- Category: `diagnose`
- Bottleneck: `developer-time`, `measurement-error`
- Repositories: 10

Also known as: Built-in per-stage profiling timers / Find by profiling that model selection is 87% and document a per-stage cost model / If self time (+helpers the port would cover) is under 2% of the run, mark 'time is in callees/I/O' and exclude from port candidates / Locate the bottleneck by comparing objective time to total time per iteration / Per-phase timers (profile_phases) / Per-stage chrono timer output / Separate physics cost from the rest and compute the end-to-end bound with Amdahl's law / Separate residual, Jacobian and solver-overhead times / Time rollouts, policy updates and noise generation per stage (rollouts_compute_time etc.) / Track inner solver time separately from total time

## Cases

### [DLR-AMR/t8code](../../analyses/DLR-AMR__t8code.md)

- Evidence: [src/t8_forest/t8_forest_partition.cxx · forest->profile->forest_offsets_runtime = -sc_MPI_Wtime ()](https://github.com/DLR-AMR/t8code/blob/4d2175a38868a7a75c6ec83460230e615d0ba47a/src/t8_forest/t8_forest_partition.cxx), [benchmarks/t8_time_fractal.cxx · sc_stats_accumulate / sc_stats_compute](https://github.com/DLR-AMR/t8code/blob/4d2175a38868a7a75c6ec83460230e615d0ba47a/benchmarks/t8_time_fractal.cxx)
- Use in training: Accumulate adapt/partition/ghost stage times separately and print min/max/mean statistics across ranks

### [EL4CTEO/fast-anything](../../analyses/EL4CTEO__fast-anything.md)

- Evidence: [src/hotspot.rs · WORTH_IT / Hotspot::worth_it](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/hotspot.rs)
- Use in training: Exclude functions whose training-step time is mostly not self compute (data waits, communication) from kernelization
- Pitfalls: even with large total time, DB/network/library waits cannot be cut by porting
- Pitfalls: --calibrate measures profiler overhead

```
pub const WORTH_IT: f64 = 0.02;
```

### [LuoXueling/MechFoundry](../../analyses/LuoXueling__MechFoundry.md)

- Evidence: [src/warp_wrapper/core/diagnostics.py · estimated: profile_phases](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/diagnostics.py)
- Use in training: Separate setup, assembly, and solve phase times to choose the next optimization target.

### [MmgTools/mmg](../../analyses/MmgTools__mmg.md)

- Evidence: [src/mmg3d/libmmg3d.c · chrono(ON,&(ctim[3])) ... PHASE 2 COMPLETED](https://github.com/MmgTools/mmg/blob/8ed2259164fa4c90be6301d247ecb1db7bd61228/src/mmg3d/libmmg3d.c)
- Use in training: Report analysis, adaptation and finalization stage times separately

### [gfo-project/Gradient-Free-Optimizers](../../analyses/gfo-project__Gradient-Free-Optimizers.md)

- Evidence: [docs/source/troubleshooting/performance.rst · Profile the Objective Function](https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/docs/source/troubleshooting/performance.rst), [src/gradient_free_optimizers/_times_tracker.py · (evaluation/iteration time tracking)](https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/src/gradient_free_optimizers/_times_tracker.py)
- Use in training: Record HPO overhead (proposal computation) and evaluation (training) time separately.

### [google-deepmind/mujoco_mpc](../../analyses/google-deepmind__mujoco_mpc.md)

- Evidence: [mjpc/planners/sampling/planner.cc · rollouts_compute_time / noise_compute_time](https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/planners/sampling/planner.cc)
- Use in training: Record per-stage planner loop timings and show them in GUI/logs.

### [jump-dev/MultiObjectiveAlgorithms.jl](../../analyses/jump-dev__MultiObjectiveAlgorithms.jl.md)

- Evidence: [src/MultiObjectiveAlgorithms.jl · optimize_inner!](https://github.com/jump-dev/MultiObjectiveAlgorithms.jl/blob/5a03dbf8605614efca19a9cd63b02132b06523d1/src/MultiObjectiveAlgorithms.jl), [papers/Dowson_et_al_2026/main.jl · percent_time](https://github.com/jump-dev/MultiObjectiveAlgorithms.jl/blob/5a03dbf8605614efca19a9cd63b02132b06523d1/papers/Dowson_et_al_2026/main.jl)
- Effect: claim: Inner 99% for bi-objective, 68% for 4-objective; source: papers/Dowson_et_al_2026/final_results.out; conditions: Gurobi, MOKP
- Use in training: In training loops too, accumulate physics/inference/update time in a wrapper to decide first what to cut.

```
function optimize_inner!(model::Optimizer)
    start_time = time()
    ...
    model.solve_time_inner += time() - start_time
    model.subproblem_count += 1
```

### [juyoung020/jsbsim-f16-cuda](../../analyses/juyoung020__jsbsim-f16-cuda.md)

- Evidence: [docs/benchmarks.md · Simulator vs. end-to-end training](https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/docs/benchmarks.md)
- Effect: claim: Physics 18% -> kernelizing cut iteration 19.0 s -> 15.6 s (matches 1/(1-0.18)~1.22); physics share ~0.2% after kernel; source: docs/benchmarks.md; conditions: PPO 1024x2, 65,500 envs, 96 decision steps x 6 frames
- Use in training: Before optimizing the sim, measure the sim share p per iteration and compute the 1/(1-p) bound first.
- Pitfalls: Even if the sim gets tens of thousands of times faster, training overall speeds up only by the sim's share; the bottleneck moves to training

```
speedup = (T_sim_old + T_rest) / (T_sim_new + T_rest)
```

### [the-dual-space/pysamoo](../../analyses/the-dual-space__pysamoo.md)

- Evidence: [docs/PERFORMANCE.md · 1. Where the time goes](https://github.com/the-dual-space/pysamoo/blob/d7c839bcb592371398cf72693d09e2584099dda7/docs/PERFORMANCE.md)
- Use in training: Before optimizing, measure the share of the fit/acquisition/evaluation stages and cut from the largest.

### [turbo-sim/pysolver_view](../../analyses/turbo-sim__pysolver_view.md)

- Evidence: [docs/development/timing.md · Solver overhead = Instrumented total - residual - Jacobian](https://github.com/turbo-sim/pysolver_view/blob/6826078ae0901e24782a804d05c90a993bec476c/docs/development/timing.md)
- Use in training: First split model-evaluation cost from algorithm overhead to decide which to cut.
- Pitfalls: Solver overhead mixes Python management and history storage beyond linear algebra. Keep a separate experiment comparing full/summary history

