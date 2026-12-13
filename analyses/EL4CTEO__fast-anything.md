# EL4CTEO/fast-anything

Commit `27cb75353acedd90265336cb78297d2052f60275` (1.8.2, pushed 2026-12-09). MIT OR Apache-2.0. The local marketplace copy is 53161c9 (11-30) and the installed plugin cache is 0.9.2; both are old versions, so the analysis is based on HEAD.

## Overview
Rust for "only the slow 5%, not the whole app". `scan` (profile and portability ranking) → `port` (records up to 500 real calls, a one-function crate + TASK.md) → the agent writes `src/lib.rs`/`src/port.rs` → `verify` (release build + replay of all calls) → `enable` → `bench` (A/A comparison) → `report`, `check` for CI. All at once with `go --agent claude|codex|<cmd>`. 15 languages (Python, JS/TS, Ruby, Java, Kotlin, Go, PHP, C, C++, **CUDA host**, Swift, C#, R, PowerShell), with Android ranking only. 12 MCP tools (`fast_scan` … `fast_doctor`, `fast_cuda_device`, `fast_cuda_trace`).

Relevance to training speedup: **partial**. On the CUDA side there are only host-function porting, an experimental Rust→NVPTX link and Nsight capture; there is no kernel optimization. The measurement statistics (A/A noise band) and holdout can be used directly in tfa.

## Speed claims
| App | Before→after | Hardware |
|---|---|---|
| Python fuzzy dedupe | 4.91 s → 42 ms, 116× | i5-10500 12 threads, Win11 (independent reproduction on i7-11700: 337×) |
| PHP / Go / TS | 55× / 21× / 20× | same |
| Java | 3× (11× for the function, the rest is JVM startup) | same |
| C mandelbrot / C++ | 3.4× / 2.7× | GitHub Actions Linux |

## Techniques
1. **2% threshold and callee/I/O distinction** (`src/hotspot.rs` `WORTH_IT=0.02`, `Hotspot::worth_it`): if self time (+ the helpers it covers) is under 2%, it is "time is in callees/I/O". Profiler overhead is measured with `--calibrate`.
2. **Porting blockers** (`blockers`, `pass_on_helper_blockers`, `covered_by`): I/O, randomness, globals, entry scripts, decorators. A helper's blocker propagates to the caller; if there is a portable caller with the same time, that caller covers it.
3. **Recorded real calls + derived cases** (`src/python/runner.py` `edges`, `derive_edges`): NaN, ±inf, -0.0, 0.0, 1e308, 5e-324, empty values and reduced inputs are posed to the original and the answers recorded. Time limit, 64 MB budget (Node).
4. **Holdout** (`src/backend.rs` `held`: `k % 5 == 4`): every 5th is hidden from the agent and replayed only at verify. Failure feedback is masked with `(held out) f(…)`.
5. **Equivalence rules** (`same`, `same_floats`): rel 1e-9 + absolute tolerance based on the maximum list size, -0.0≠0.0, 3≠3.0, list≠tuple, even dict key order; for NumPy, shape, dtype, NaN positions and sign must match. Tolerances are fixed.
6. **A/A comparison benchmark** (`src/bench.rs` `order`, `verdict`, `Spread::band`): each round runs original, original, Rust in left-rotating order (spreading drift evenly over all sides), with 1 warm-up per side. The band comes from the quartiles of the A/A change (Python `statistics.quantiles(n=4)` method); faster/slower is reported only when the quartile of the Rust change is outside the band, otherwise noise. Judged by wall clock; CPU time (Unix child rusage, Windows Job Object) is for reference. If the outputs of the two original runs differ, the result is inconclusive.
7. **CI check** (`src/check.rs`): rebuild and replay active ports → app benchmark. `output_mismatch` / `regression` (q1 > max(A/A band, --max-slowdown)) / `inconclusive` / `pass`. A port whose replay fails is disabled automatically.
8. **Per-call speed guard** (`src/pipeline.rs`): enable is refused if Rust is slower per call.
9. **Original hash** (`src/state.rs` `Ctx::stale`, `src/sha256.rs`): if the original changes, the port is stale.
10. **Reversible swap** (`src/python.rs` `enable`/`shim`): marker block at the end of the original module, byte-exact restoration preserving the BOM, `FAST_ANYTHING_DISABLE=1`.
11. **CUDA** (`src/cuda.rs`): `cuda-trace`: capture original/current with `nsys profile --trace=cuda,nvtx --sample=none`. `cuda-device` (experimental): `rustc --target=nvptx64-nvidia-cuda --emit=asm -C opt-level=3` → `ptxas` → `nvcc --device-c` wrapper → `nvcc --device-link --cubin`.

## Verification and measurement
CI: fmt/clippy/test, node tests for the npm wrapper, per-language end-to-end (the reference port `examples/*/reference/` stands in for the agent), SwiftPM and Xcode. Release: 5-target build, `verify-tag` (tag = Cargo.toml = 2 plugin manifests = npm = CHANGELOG `## version`), the CHANGELOG section as release notes, npm (@el4cteo/fast-anything + optionalDependencies platform packages) and crates.io publishing. `tests/plugin_manifests.rs` checks that manifest versions match.

## Anti-patterns
- Using the test suite as the profiling workload: it must be a representative workload.
- Passing verify by editing the record file.
- Comparing device (ART) time with host time.

## Sources
- https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/bench.rs
- https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/check.rs
- https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/backend.rs
- https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/python/runner.py
- https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/hotspot.rs
- https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/cuda.rs
- https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/mcp.rs
