# Block regressions against fixed hardware (`ci-perf-gate`)

- Category: `measurement`
- Bottleneck: `algorithmic-complexity`, `correctness-risk`, `measurement-error`
- Repositories: 14

Also known as: ASV asv compare on every PR on an AWS GPU runner, with mean and max solver iteration counts also as metrics / Assert in cargo test that the median time of hot-path functions is under a generous cap (about 40x the expectation) / Benchmark comparison comment of base/head two commits on every PR / Benchmark comparison summary with AirspeedVelocity on every PR / Nightly runs on fixed machines + regression detection + automatic issue creation / ODE and ensemble end-to-end solve benchmark SUITE in the PR workflow / Per-example performance and quality gate vs fixed A10G baselines + per-commit trend feed / Summarize benchmark comparison results with AirspeedVelocity on every PR / Track pytest-benchmark baseline comparison (fail if over 125% of the mean) + memray peak memory + scaling exponents + import module count with Bencher / Warn at 120-130% and fail at 200% versus the GPU/CPU PID history / When a PR gets the benchmark label, compare per-group benches with AirspeedVelocity / check — rebuild and replay active ports then bench the app; fail on original change, replay failure, output mismatch, or a regression beyond both the A/A band and --max-slowdown (ports failing replay are auto-disabled) / gate checks per-function max_times_original/max_ms budgets in gate-settings.json against the last bench result of the same port version / regbench fails only on quality metrics (±0.5 %) and reports time and iteration counts vs baseline. Pre-push preflight gate

## Cases

### [CNCKitchen/smartInfillGenerator](../../analyses/CNCKitchen__smartInfillGenerator.md)

- Evidence: [crates/filasim-core/src/bin/regbench.rs · Module docs (QUALITY Q fails under --check, INFO I is report only)](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/crates/filasim-core/src/bin/regbench.rs), [crates/filasim-core/tests/regbench-baseline.tsv · Baseline](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/crates/filasim-core/tests/regbench-baseline.tsv), [scripts/preflight.mjs · pre-push gate](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/scripts/preflight.mjs)
- Use in training: For speed refactors, gate on preserved quality and only report speed changes.
- Pitfalls: Time was excluded from failure conditions due to machine noise and thread count differences

### [EL4CTEO/fast-anything](../../analyses/EL4CTEO__fast-anything.md)

- Evidence: [src/check.rs · performance / evaluate](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/check.rs)
- Use in training: In CI, check on every commit that the optimized training step keeps both accuracy and throughput
- Pitfalls: within noise or variable output exits successfully as inconclusive
- Pitfalls: --runs minimum 3

### [JuliaControl/ModelPredictiveControl.jl](../../analyses/JuliaControl__ModelPredictiveControl.jl.md)

- Evidence: [.github/workflows/benchmark.yml · MilesCranmer/AirspeedVelocity.jl@action-v1](https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/.github/workflows/benchmark.yml), [benchmark/benchmarks.jl · SUITE](https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/benchmark/benchmarks.jl)
- Use in training: For every training-code PR, compare BenchmarkTools results per group (sim step, estimator, controller) against the base branch.
- Pitfalls: shared ubuntu-latest runners are noisy - PR comment comparison, not regression blocking

### [SciML/DifferentialEquations.jl](../../analyses/SciML__DifferentialEquations.jl.md)

- Evidence: [benchmark/benchmarks.jl · SUITE](https://github.com/SciML/DifferentialEquations.jl/blob/315408726434ae798ed778f76f15b143adccbda5/benchmark/benchmarks.jl), [.github/workflows/benchmark.yml · benchmark](https://github.com/SciML/DifferentialEquations.jl/blob/315408726434ae798ed778f76f15b143adccbda5/.github/workflows/benchmark.yml)
- Use in training: Benchmark single-trajectory and ensemble (batch) paths separately to isolate batch overhead.

```
eprob = EnsembleProblem(ode_prob; prob_func)
SUITE["ensemble"]["serial_100"] = @benchmarkable solve($eprob, Tsit5(), EnsembleSerial(); trajectories = 100)
```

### [SciML/FiniteVolumeMethod.jl](../../analyses/SciML__FiniteVolumeMethod.jl.md)

- Evidence: [.github/workflows/benchmark.yml · MilesCranmer/AirspeedVelocity.jl@action-v1](https://github.com/SciML/FiniteVolumeMethod.jl/blob/c763fd3f7d1ada547265ed1484e128c2537cd6de/.github/workflows/benchmark.yml), [benchmark/benchmarks.jl · SUITE](https://github.com/SciML/FiniteVolumeMethod.jl/blob/c763fd3f7d1ada547265ed1484e128c2537cd6de/benchmark/benchmarks.jl)
- Use in training: Compare the training-step benchmark suite (SUITE) against the base branch on every PR to make regressions visible.
- Pitfalls: ubuntu-latest shared runner - noisy, summary report rather than a block (inferred)

### [SciML/ModelingToolkit.jl](../../analyses/SciML__ModelingToolkit.jl.md)

- Evidence: [.github/workflows/benchmark.yml · Benchmark this PR (BASE_SHA/HEAD_SHA checkout)](https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/.github/workflows/benchmark.yml), [benchmark/benchmarks.jl · SUITE[mtkcompile / ODEProblem / init / sparse_analytical_jacobian]](https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/benchmark/benchmarks.jl)
- Use in training: Build a separate benchmark suite for model build time and RHS/Jacobian call time in sim and training code to catch PR regressions.
- Pitfalls: Run the first call (mtkcompile(model), init(prob)) once before benchmarking to exclude compile time from the measurement

```
SUITE["mtkcompile"] = @benchmarkable mtkcompile($model)
sparse_analytical_jacobian["f_iip"] = @benchmarkable $(prob.f.jac.f_iip)($out, ...)
```

### [SciML/OrdinaryDiffEq.jl](../../analyses/SciML__OrdinaryDiffEq.jl.md)

- Evidence: [.github/workflows/benchmark.yml · AirspeedVelocity.jl action](https://github.com/SciML/OrdinaryDiffEq.jl/blob/fff26e8ae9f8e659f7bd40fe3898d585eac84afb/.github/workflows/benchmark.yml), [benchmark/benchmarks.jl · SUITE](https://github.com/SciML/OrdinaryDiffEq.jl/blob/fff26e8ae9f8e659f7bd40fe3898d585eac84afb/benchmark/benchmarks.jl)
- Use in training: Compare the sim and training-step benchmark suite against the base commit on every PR
- Pitfalls: ubuntu-latest shared runner so noise is large (not fixed hardware)

### [breuerpeter/nexus](../../analyses/breuerpeter__nexus.md)

- Evidence: [docs/reference/benchmarking.md · ## The regression gates](https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/docs/reference/benchmarking.md), [scripts/ci/examples_baselines.json · min_frac/max_frac](https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/scripts/ci/examples_baselines.json)
- Use in training: Put env steady throughput and training-quality metrics in the same gate so speed optimizations do not change results
- Pitfalls: Baselines updated only by an intentional --update-baselines run

### [erkamyaman/rust-anything](../../analyses/erkamyaman__rust-anything.md)

- Evidence: [src/gate_settings.rs · budgets_check / evaluate_budgets](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/gate_settings.rs)
- Use in training: Set a training-step throughput (SPS) floor as a budget so regressions cannot pass
- Pitfalls: gate does not run bench itself — bench, then gate
- Pitfalls: Only the user may raise budgets

### [newton-physics/newton](../../analyses/newton-physics__newton.md)

- Evidence: [asv/benchmarks/simulation/bench_mujoco.py · bench_mujoco](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/asv/benchmarks/simulation/bench_mujoco.py)
- Use in training: Block performance regressions at the PR stage

### [pybamm-team/PyBaMM](../../analyses/pybamm-team__PyBaMM.md)

- Evidence: [packages/pybamm/tests/benchmarks/README.md · --benchmark-compare-fail=mean:125% / scaling-exponent / peak-memory](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm/tests/benchmarks/README.md), [.github/workflows/benchmarks_pr.yml · Benchmarks (PR) - path filter, then run in a Docker image](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/.github/workflows/benchmarks_pr.yml)
- Use in training: Compare training-step time, memory and growth exponent versus size against a baseline on every PR
- Pitfalls: Peak memory is run for only that benchmark in a fresh interpreter because the cache of earlier benchmarks shakes it by a few percent

```
nox -s benchmark-time -- --benchmark-compare=baseline --benchmark-compare-fail=mean:125%
- scaling-exponent — p in time ~ size**p for each record_scaling series.
```

### [pytorch/benchmark](../../analyses/pytorch__benchmark.md)

- Evidence: [regression_detector.py · regression-detection entry point](https://github.com/pytorch/benchmark/blob/1b11265ba1eda66ac90330649a48c569693eee07/regression_detector.py)
- Use in training: Block training-throughput regressions in CI

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- Evidence: [.github/hpc-benchmark.yml · alert_threshold 120% / fail_threshold 200%](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/.github/hpc-benchmark.yml), [.github/workflows/benchmark.yml · run_benchmarks.jl (PkgBenchmark judge vs main)](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/.github/workflows/benchmark.yml)
- Use in training: Block training-throughput regressions at the PR stage by comparing against fixed-machine history
- Pitfalls: Cloud VM results fluctuate - trust only large differences and allocation differences (docs)

### [viccuad/avian_fdm](../../analyses/viccuad__avian_fdm.md)

- Evidence: [tests/perf_limits.rs · median_ns / check / scalar_lookup_under_100ns](https://github.com/viccuad/avian_fdm/blob/be5cd30eacc7de1976fc33e9c679df259b845c45/tests/perf_limits.rs)
- Use in training: Put generous time-cap tests on environment-step hot paths to block algorithmic-complexity regressions in ordinary tests.
- Pitfalls: Excluded from coverage-instrumented builds (#![cfg(not(coverage))])
- Pitfalls: Catches only catastrophic regressions such as O(n^2), not small ones

```
/// Limits are ~40x the expected times on an AMD Ryzen 9 7950X so that slow CI runners pass without false positives.
fn median_ns<F: Fn()>(n: usize, f: F) -> u64 {
...
black_box(coeff.evaluate(black_box(0.087), black_box(2_000_000.0)));
```

