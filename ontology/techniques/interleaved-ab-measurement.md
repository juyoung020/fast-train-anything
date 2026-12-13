# Alternate two git refs on the same machine without storing baselines (fresh interpreter (`interleaved-ab-measurement`)

- Category: `measurement`
- Bottleneck: `measurement-error`, `thread-oversubscription`
- Repositories: 11

Also known as: Alternate the baseline (eager) and candidate (compiled) every iteration to cancel frequency and load changes, with the median speed ratio / Alternately run two git refs on the same machine without saving a baseline (new interpreter, warmup, gc.collect+gc.freeze, min statistic), with two conditions of ratio + minimum difference, a recheck run, and noise-floor calibration by A/A / Each round runs original, original (A/A control) and Rust in left-rotating order; the IQR of A/A change is the noise band, and faster/slower is called only when the Rust change IQR is outside it / Freshly export both trees and measure alternately on the same GPU / Measure alternately paired with the baseline (cuBLASLt) and control noise with input rotation, clock locking, L2 flushing and cooldown / Pin to 1 CPU thread, 1 warmup then median of 7 runs in fresh processes. Compare original and final with the same harness and forbid concurrent processes / Run binaries of two revisions in alternating pairs, discard one warmup, record median, range, and load / Run variants alternately in separate processes and compare medians / Same-process ABBA interleaved measurement / Time two implementations alternately front and back, and report the median and range of pairwise ratios / Timing with random and crossed rounds, 1 BLAS thread, and separate clean/instrumented runs

## Cases

### [EL4CTEO/fast-anything](../../analyses/EL4CTEO__fast-anything.md)

- Evidence: [src/bench.rs · order / verdict / Spread::band / quartiles](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/bench.rs)
- Use in training: When comparing training throughput, run the same config twice to measure the noise band first and count only improvements outside it
- Pitfalls: default 5 rounds = 11 original runs, 6 Rust runs (1 warmup per side)
- Pitfalls: verdict by wall clock; CPU time (sum of child processes, Windows Job Object) is for core-cost reference
- Pitfalls: inconclusive if original output differs between runs

```
fn verdict(aa: &Spread, change: &Spread) -> Verdict {
    let band = aa.band();
    if change.q3 < -band { Verdict::Faster }
    else if change.q1 > band { Verdict::Slower }
    else { Verdict::Noise }
}
```

### [JustVugg/colibri](../../analyses/JustVugg__colibri.md)

- Evidence: [docs/benchmarking.md · Change one variable at a time ... interleave baseline and candidate](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/docs/benchmarking.md), [docs/experiments/glm52-decode-failure-ledger-2026-07-31.md · Do not compare separate processes without an interleaved ABBA control](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/docs/experiments/glm52-decode-failure-ledger-2026-07-31.md)
- Effect: claim: a fused kernel that looked +7.1% across processes was -18.8% in same-process ABBA; source: docs/experiments/glm52-decode-failure-ledger-2026-07-31.md; conditions: same predicted output
- Use in training: Measure training speed A/B alternately in the same session and stop measuring if an independent control metric (CPU bandwidth, etc.) wobbles.

### [LuoXueling/MechFoundry](../../analyses/LuoXueling__MechFoundry.md)

- Evidence: [examples/benchmarks/overview_performance/run.py · benchmark script](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/examples/benchmarks/overview_performance/run.py)
- Use in training: For before/after training-speed comparisons, alternate runs on the same machine to cancel thermal and load drift.

### [PINNeAPPle-Labs/PINNeAPPle](../../analyses/PINNeAPPle-Labs__PINNeAPPle.md)

- Evidence: [benchmarks/native_backend.py · _pairs](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/benchmarks/native_backend.py)
- Use in training: When doing training-speed A/B on a shared GPU/CPU, time with interleaved pairs rather than blocks and report the median ratio.
- Pitfalls: Record only the reference time when there is no compiler so the fallback path is not timed as if native

```
Timing the two backends in separate blocks was the first version, and on a machine that is
also running other work it produced speedups that disagreed with themselves by a factor of four
Interleaving them pairs every C measurement with an adjacent NumPy one
```

### [anomalyco/rune](../../analyses/anomalyco__rune.md)

- Evidence: [scripts/bench-streaming-commit.py · module docstring "Alternate two perf-profile streaming_commit_bench binaries"](https://github.com/anomalyco/rune/blob/4262ca1a28ff4dc247810d8b9ba00a9789755459/scripts/bench-streaming-commit.py), [perf/streaming-commit.md · Paired measurements](https://github.com/anomalyco/rune/blob/4262ca1a28ff4dc247810d8b9ba00a9789755459/perf/streaming-commit.md)
- Use in training: Compare training-step optimizations before/after by alternating runs (ABAB...) on the same machine and record os.getloadavg alongside.
- Pitfalls: High-load batches cannot settle timing conclusions. Keep them as 'noise experiments' rather than discarding.
- Pitfalls: Do not add nested phase times (view, layout) to commit.

```
The runner discards one warm-up per binary, alternates order in seven pairs,
records machine load and every result, and reports medians and ranges.
Time advances deterministically; the process does not sleep to pace frames.
```

### [dietmarwo/SQP-craft](../../analyses/dietmarwo__SQP-craft.md)

- Evidence: [docs/performance-30/RESULTS.md · One pinned numerical thread, one warmup plus seven measured fresh-process repetitions](https://github.com/dietmarwo/SQP-craft/blob/912875425e277750b42ccba992d4561e8d4a0da2/docs/performance-30/RESULTS.md)
- Use in training: Judge speedups with pinned threads, fresh processes and medians; if noise is suspected, increase run count and remeasure.
- Pitfalls: A measurement that looked like a 12% regression was under 1% when rechecked with 9 runs. Slow samples were kept, not deleted

### [optiland/optiland](../../analyses/optiland__optiland.md)

- Evidence: [benchmarks/perf_regression.py · module docstring (--fail-ratio, --min-delta, --confirm-repeats)](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/benchmarks/perf_regression.py)
- Use in training: Judge training-step optimizations by same-machine A/B interleaved measurement + A/A noise calibration instead of a stored absolute baseline
- Pitfalls: The minimum cannot see costs that occur only in some calls (stated in the docs)
- Pitfalls: Shared CI runner noise is large, so small regressions can pass - measure on a quiet local machine too
- Pitfalls: A PR that changes dependencies is an apples-to-oranges comparison

```
# Each repeat runs each ref once, in a fresh interpreter. The order alternates between repeats
# The statistic is the minimum over all timed calls of all repeats.
# surfaces_trace_conic_oap gave ratios of 1.22 and 0.80 (same code, GitHub runners)
```

### [pranjalssh/fast.cu](../../analyses/pranjalssh__fast.cu.md)

- Evidence: [gb300/nvfp4/README.md · Benchmark modes: current / clock-pinned / sustained / triton](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/README.md), [h100/matmul.cu · verify against cuBLAS (also serves as warmup), repeat_times](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul.cu)
- Use in training: Measure before and after a training-step optimization alternately in the same process and separate thermal and clock variation
- Pitfalls: Every run must first pass the accuracy and determinism checks before timing
- Pitfalls: Report the paired rounds won as well

```
- `current`: rotating inputs, alternating ours/cuBLASLt order, five paired rounds.
- `clock-pinned`: the same protocol with the SM clock fixed at 1305 MHz.
- `sustained`: alternating 60-second blocks and post-warmup tail latency.
- `triton`: hot-loop timing with a 256 MiB L2 clear before each measured launch.
```

### [pytorch/benchmark](../../analyses/pytorch__benchmark.md)

- Evidence: [userbenchmark/dynamo/dynamobench/common.py · speedup_experiment](https://github.com/pytorch/benchmark/blob/1b11265ba1eda66ac90330649a48c569693eee07/userbenchmark/dynamo/dynamobench/common.py)
- Use in training: Compare before and after optimization by alternately timing the training step in the same process
- Pitfalls: With input randomization (randomize_input), result accuracy must be checked too
- Pitfalls: Times measured with the profiler on are not used

```
for rep in trange(args.repeat, desc="running benchmark"):
    # interleave the runs to handle frequency scaling and load changes
    with torch.compiler.set_stance("force_eager"):
        timings[rep, 0], expected_output = timed(model, model_iter_fn, inputs, ...)
    timings[rep, 1], actual_output = timed(model, frozen_model_iter_fn, inputs, ...)
# profiler traces in a separate run - prevent contaminating wall-clock numbers
```

### [tangency-labs/fieldcraft](../../analyses/tangency-labs__fieldcraft.md)

- Evidence: [docs/manual/fluid/gpu.md · les_cost (variants run alternately as separate processes with FIELDCRAFT_LES_VARIANT)](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/docs/manual/fluid/gpu.md)
- Use in training: When comparing kernel variants, remove thermal and cache bias with alternating processes instead of sequential runs in the same process.

### [turbo-sim/pysolver_view](../../analyses/turbo-sim__pysolver_view.md)

- Evidence: [docs/development/timing.md · What each timing means / Fairness and interpretation](https://github.com/turbo-sim/pysolver_view/blob/6826078ae0901e24782a804d05c90a993bec476c/docs/development/timing.md), [development/root_step_control/run_timing_benchmark.py · main](https://github.com/turbo-sim/pysolver_view/blob/6826078ae0901e24782a804d05c90a993bec476c/development/root_step_control/run_timing_benchmark.py)
- Use in training: When comparing before and after a training-step optimization, remove measurement error with randomly crossed runs, warmup exclusion and instrumented/uninstrumented separation.
- Pitfalls: BLAS/OpenMP thread counts must be set before NumPy import, so run the file directly instead of python -m
- Pitfalls: The instrumentation timer temporarily replaces the measured function and restores it even on exceptions. The instrumented run time is not used as clean total time
- Pitfalls: For native (MINPACK) internal kernel time, report 'none' rather than 0

```
21 randomized/interleaved timing rounds, five solves per batch,
three warmup solves per problem/solver. Each configuration has both clean
total-time measurements and separate instrumented measurements.
```

