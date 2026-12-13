# card: verify

Proves the native program matches the frozen reference across L1 (kernel), L2 (trajectory), L3 (distributions), and L4 (training outcome) while keeping measurement honest. Time goes to tracking down numerical drift, RNG call-order mismatches, and uncalibrated tolerances.

## Design decisions

### Precision and numerical parity
Match the reference low-precision tolerance band and isolate precision-sensitive sums or transcendentals.
- `ulp-accuracy-tiers` — Use when choosing between fast-math and strict-IEEE transcendentals against per-kernel L1 tolerances.
- `single-source-dual-precision` — Use when templating a kernel on scalar dtype lets L1 check fp64 reference parity alongside the fp32 path.
- `fp64-accumulator-fp32-terms` — Use when large fp32 reductions drift past tolerance and require an fp64 accumulator.

### Determinism and RNG alignment
Keep reductions order-invariant and bind every RNG site to injected truth draws under verification.
- `deterministic-atomics-scatter-sort` — Use when atomic scatter order varies across runs and sort-then-reduce restores bitwise determinism.
- `deterministic-shuffle-permutation` — Use when minibatch order must match across verification and resumed training runs.
- `exact-op-precision-consistency` — Use when identical ops across rollout and update must produce bitwise-identical logits.

### Boundary and divergence guards
Check invariants once at module boundaries and surface non-finite values or degenerate cases loudly.
- `physics-divergence-guard` — Use when stiff or chaotic dynamics can overflow and must flag diverging envs explicitly.
- `nonfinite-guard-early-return` — Use when device non-finite flags ride with async logs to halt cleanly with the last checkpoint.
- `ambiguity-fallback-exact-path` — Use when degenerate geometry or contact ties need a deterministic tie-breaking path for L1 parity.

### Precision-preserving formulations
Reformulate sensitive state updates before promoting every buffer to fp64.
- `relative-coordinates` — Use when subtracting large offsets removes cancellation error in fp32 state or observations.
- `compensated-state-accumulation` — Use when small per-step increments stall in fp32 and compensated updates keep L2 on track.
- `mixed-precision-refinement` — Use when iterative solves verify cleanly with a cheap fp64 residual correction pass.

### Measurement hygiene (B6)
Verify before timing, separate setup from steady state, and prune tuning spaces analytically.
- `wave-quantization-tile-select` — Use when scoring tile shapes against SM count before trusting isolated kernel timings.
- `analytic-search-space-pruning` — Use when filtering invalid smem or register tile configs by formula before measuring.

## Built in
Skeleton: sentinel prefill (`sentinel_prefill`), FTA_OFF flags (`flag_enum`), NVTX fta_step ranges (`nvtx_steps`). Parts: verification harness (`verify_harness`), module replay (`replay`), injected RNG (`injected_rng`), sync/alloc trap (`guard`), deterministic reductions (`reduce`). Harness: `tfa_baseline`, `tfa_verify`, `tfa_bisect`, `tfa_lint`, `tfa_report`, `fta_prof`.

## More
`tfa onto search "deterministic reduction bitwise parity tolerance"` for everything else; `tfa card verify --all` for all 125 ids.

## Reference (125 techniques)

### measurement (42)
- ci-perf-gate — For speed refactors, gate on preserved quality and only report speed changes. (repos: 14, evidence: CNCKitchen/smartInfillGenerator)
- bench-record-provenance — Always attach hardware info to training speed reports (repos: 12, evidence: EL4CTEO/fast-anything)
- interleaved-ab-measurement — When comparing training throughput, run the same config twice to measure the noise band first and count only improvements outside … (repos: 11, evidence: EL4CTEO/fast-anything)
- mfu-accounting — Compare tuning effects by MFU (repos: 4, evidence: huggingface/picotron)
- thread-count-scaling-sweep — Choose CPU env worker count from a scalability curve, not by guess (repos: 2, evidence: radarsimx/radarsimpy)
- optimization-barrier-asm — Wrap results in black_box in Rust kernel benches (repos: 2, evidence: bheisler/criterion.rs)
- frozen-holdout-sizes — Remeasure training speed optimizations with env counts and model sizes not used in tuning to confirm they are not fitted … (repos: 1, evidence: dietmarwo/SQP-craft)
- gpu-partition-mode-sweep — If a small model cannot fill one GPU, fill it via GPU partitioning (MIG/CPX) or multiple processes per GPU; use … (repos: 1, evidence: llnl/professor)
- instruction-count-ci-benchmark — Separate kernel and step-function regression checks by instruction count (deterministic) from data-loading and startup time by wall clock to reduce … (repos: 1, evidence: pylint-dev/pylint)
- measured-tuning-constants — Sweep constants like batch size and chunk size over several problem sizes and record the basis with the noise range. (repos: 1, evidence: tangency-labs/fieldcraft)
- mesh-independence-sweep — When generating surrogate-training data, choose resolution by an accuracy tolerance to build data at the cheapest sufficient resolution (repos: 1, evidence: OwenTWebb/slipstream)
- model-size-ladder — Use a small surrogate early in training and a large one later (a multi-fidelity curriculum). (repos: 1, evidence: peterdsharpe/NeuralFoil)
- negative-result-ledger — Record failed training optimization attempts with numbers, causes and reopen conditions to avoid repeating mistakes. (repos: 1, evidence: JustVugg/colibri)
- scheduling-only-autotune — A training throughput tuner should turn only result-invariant knobs like thread count and pipeline depth, judging result-changing settings (precision, batch, … (repos: 1, evidence: JustVugg/colibri)
- system-state-pinning-for-bench — For training-speed A/B, make cache and clock state identical and repeat several times (repos: 1, evidence: mlcommons/training_results_v6.0)
- adaptive-iteration-count — Training step and kernel benches also auto-pick iteration counts to a target time instead of fixed counts (repos: 1, evidence: google/benchmark)
- allocated-device-seconds-incl-idle — Counting multi-GPU training cost including idle allocations exposes GPU idle time as a number. (repos: 1, evidence: FluidsBench/fluidsbench-submission)
- bootstrap-change-detection — For each optimization PR, count improvement/regression only when 'significant and above threshold' vs baseline (repos: 1, evidence: bheisler/criterion.rs)
- bus-bandwidth-metric — Convert the training loop's gradient-sync time into busbw to see what percent of the PCIe/NVLink ceiling it reaches (repos: 1, evidence: NVIDIA/nccl-tests)
- commit-pinned-bench-options — Keep performance trend graphs comparing the same work even when defaults change (repos: 1, evidence: Genesis-Embodied-AI/Genesis)
- counter-multiplex-vs-rerun — For repetitive work like training steps, run N fixed-seed steps several times to collect counters without multiplexing (repos: 1, evidence: andikleen/pmu-tools)
- differential-flamegraph — Compare training-step profiles before/after optimization to see which functions shrank or newly appeared (repos: 1, evidence: brendangregg/FlameGraph)
- dof-normalized-perf-index — Normalize training throughput as "core-time per entity-step" instead of env-step/s so comparison works across different scales and thread counts (repos: 1, evidence: trixi-framework/Trixi.jl)
- gpu-cpu-clock-regression — When overlaying GPU kernel intervals and CPU environment steps on one timeline, calibrate both offset and slope (repos: 1, evidence: wolfpld/tracy)
- harness-overhead-calibration — In script-level comparisons of training, measure Python startup and import time separately and subtract, or switch to in-process measurement (repos: 1, evidence: sharkdp/hyperfine)
- hot-batch-size-prediction — Time very short kernels bundled several times and divide by the iteration count (repos: 1, evidence: NVIDIA/nvbench)
- jittered-sampling-interval — When building your own sampler or periodic perf logger, jitter the interval and also record how far it lagged (repos: 1, evidence: benfred/py-spy)
- machine-noise-control — Leave throttle reasons with training-speed records to filter out thermal and power-limited intervals (repos: 1, evidence: pytorch/benchmark)
- malloc-counting-benchmark — Print allocation counts in the same table as time to see right away whether "allocation is the reason it is … (repos: 1, evidence: RobotLocomotion/drake)
- microbench-calibrated-machine-model — Design SIMD kernels based on the real instruction costs of the target CPU (Grace, Zen) (repos: 1, evidence: RRZE-HPC/OSACA)
- opt-merge-requires-benchmark — Keep training-kernel optimizations only when they show a gain on a fixed benchmark, and keep the simple reference version as … (repos: 1, evidence: tensorflow/tflite-micro)
- performance-profile-aggregate — When comparing training recipes across several environments and tasks, look at a performance profile ('how often is it close to … (repos: 1, evidence: mlcommons/algorithmic-efficiency)
- pin-gain-with-test — Pin hot-loop optimizations (call counts, allocation counts, sync counts) with counter tests to prevent regressions (repos: 1, evidence: M-BSquared/CorvusGCS)
- randomized-env-offset — Accept CPU micro-optimizations (a few percent gain) only as an average over several layout randomizations (repos: 1, evidence: sharkdp/hyperfine)
- repetition-aggregate-stats — Compare training throughput with median plus CV; withhold conclusions if CV is large (repos: 1, evidence: google/benchmark)
- significance-tested-perf-compare — Judge training-step speed improvements by the significance of repeated samples, not a single measurement (repos: 1, evidence: Pyomo/pyomo)
- soak-memory-cap-test — Catch memory leaks in long RL training and replay buffers in CI with a short soak run plus a cap … (repos: 1, evidence: M-BSquared/CorvusGCS)
- staticcheck-model-vs-measurement — Compute the theoretical ceiling before optimizing, and judge remaining headroom by what % of the ceiling the measurement reaches (repos: 1, evidence: RRZE-HPC/kerncraft)
- tail-latency-budget-report — Report policy/MPC inference latency as p95/max and failure count rather than the mean, and use it to judge submission limits … (repos: 1, evidence: meco-group/CCTA-impact-2026)
- throttle-aware-sample-discard — When comparing long training speeds, record the GPU clock too and exclude intervals where the clock dropped (repos: 1, evidence: NVIDIA/nvbench)
- tsc-timestamp-calibrated — For CPU-side environment-step and data-preprocessing micro-instrumentation, use TSC instead of chrono for a few ns of overhead (repos: 1, evidence: wolfpld/tracy)
- zero-cost-opt-in-timing-wrapper — Make training-loop instrumentation hooks return the original function when off so measurement code does not cut default-path speed (repos: 1, evidence: quarto-dev/quarto-cli)

### diagnose (38)
- layered-profiling — Attach one decorator per training-loop stage to get both an Nsight timeline and per-rank min/max times (repos: 12, evidence: EL4CTEO/fast-anything)
- amdahl-split-timing — Accumulate adapt/partition/ghost stage times separately and print min/max/mean statistics across ranks (repos: 10, evidence: DLR-AMR/t8code)
- effective-bandwidth-metric — Target 85-90% of rated HBM for reduction/normalization kernels (repos: 5, evidence: Dao-AILab/quack)
- preflight-memory-budget — Filter parallel configs before running to save OOM attempts and restart time. (repos: 5, evidence: dietmarwo/SQP-craft)
- straggler-rank-detection — First-line metric for finding per-rank dataloader or thermal throttling issues in multi-GPU RL/LLM training (repos: 3, evidence: stas00/ml-engineering)
- cache-upper-bound-headspace — In RL too, run only training steps on a fixed observation batch to compute the upper bound of data/env improvements … (repos: 1, evidence: facebookresearch/spdl)
- collective-flight-recorder — Point to hangs and slowdowns of large jobs by rank. (repos: 1, evidence: ref/meta)
- copy-volume-sampling — Find lines with many numpy<->torch conversions and .cpu() copies and switch to zero-copy or GPU residency (repos: 1, evidence: plasma-umass/scalene)
- cpu-headroom-noisy-neighbour — Do not scale env/loader workers to the core count; leave CPU headroom for the training process's kernel launches (repos: 1, evidence: facebookresearch/spdl)
- device-choice-benchmark — GPUs are not necessarily faster for ~11k-param models — measure step time, convert to full-run time, and choose. (repos: 1, evidence: clementdumeril/WingJEPA)
- dry-run-workload-dump — Compare the cost of alternative algorithms in advance by workload counts alone, with no C++ changes (repos: 1, evidence: radarsimx/radarsimpy)
- gpu-clock-boost — Only after confirming compute-bound. (repos: 1, evidence: NVIDIA-NeMo/Megatron-Bridge)
- pairwise-regroup-straggler-precheck — Find slow nodes in 2 rounds without manual bisection and remove them before training. (repos: 1, evidence: intelligent-machine-learning/dlrover)
- per-chip-batch-comm-roofline — Decide parallelism strategy and batch size by calculation first (repos: 1, evidence: ref/google)
- portability-blockers — Automatically flags that RNG/global-state-dependent functions in env code must be isolated before kernelization (repos: 1, evidence: EL4CTEO/fast-anything)
- queue-stats-bottleneck-locate — Log queue lengths between collection, preprocessing and training stages to decide which side to scale (repos: 1, evidence: facebookresearch/spdl)
- signal-deferral-python-native-split — Use the per-line 'Python % vs native %' to tell lines already fast via numpy/torch calls from pure-Python loop lines … (repos: 1, evidence: plasma-umass/scalene)
- threading-layer-check — Numba/OpenMP-based envs should check and warn about the actual threading backend at startup. (repos: 1, evidence: camUrban/PteraSoftware)
- threshold-allocation-sampling — Track at low cost on which lines the replay buffer and rollout storage grow memory (repos: 1, evidence: plasma-umass/scalene)
- allocation-count-diagnostics — In JIT-language (Julia, JAX, Numba) environment steps, make zero allocations per step a contract and measure it automatically. (repos: 1, evidence: WIAS-PDELib/VoronoiFVM.jl)
- comm-comp-overlap-ratio — In DDP/FSDP training, a low overlap ratio justifies tuning bucket size, prefetch and stream placement (repos: 1, evidence: facebookresearch/HolisticTraceAnalysis)
- complexity-fit-bigo — Check the polynomial order of env step time growth with entity count or horizon length (finds e.g. N^2 collision checks) (repos: 1, evidence: google/benchmark)
- ecm-performance-model — In CPU parallel env sims, precompute from how many cores memory bandwidth saturates to set the worker-count cap (prevents oversubscription) (repos: 1, evidence: RRZE-HPC/kerncraft)
- folded-stack-aggregation — Fold training-process stacks from py-spy/perf to see the width share of Python overhead, dataloader and kernel launch (repos: 1, evidence: brendangregg/FlameGraph)
- gil-idle-aware-sampling — If %GIL is near 100%, Python thread parallelism is pointless -> move to multiprocessing, native code, or GPU (repos: 1, evidence: benfred/py-spy)
- hw-counter-derived-metrics — Check whether a CPU env sim is memory-bound (arithmetic intensity < machine balance) and move to SoA/SIMD if the vectorization … (repos: 1, evidence: RRZE-HPC/likwid)
- inject-solver-runtime-stats — Do not use the generated solver as a black box - get the solve time and failure code back together … (repos: 1, evidence: meco-group/impact)
- latency-split-queue-device — Break inference/training step time into device execution, wait and pre/postprocessing to locate the bottleneck first (repos: 1, evidence: DEEPX-AI/dx_rt)
- marker-region-counters — Wrap only the env-step region of the training loop and look at the counters (repos: 1, evidence: RRZE-HPC/likwid)
- null-injection-zero-cost-annotation — Keep env-step, rollout and update ranges always annotated in training code and let Nsight be injected only when profiling (repos: 1, evidence: NVIDIA/NVTX)
- per-process-vram-attribution — When several training and inference jobs share a GPU, check per process who holds the VRAM, and bound the monitoring … (repos: 1, evidence: shanselman/gputaskman)
- registered-string-handles — For ranges called thousands of times per step, registered strings reduce instrumentation distortion (repos: 1, evidence: NVIDIA/NVTX)
- smallest-layer-first-porting — Accelerate training pipelines starting with in-framework optimization (removing host round trips, compilation, batching); custom kernels last (repos: 1, evidence: K-Dense-AI/scientific-agent-skills)
- static-port-pressure-throughput — Feed the assembly of SIMD reward/dynamics loops to statically check port bottlenecks (FMA port saturation vs load ports) (repos: 1, evidence: RRZE-HPC/OSACA)
- tight-feedback-loop-first — Training-speedup work too should first build a 'fixed-seed step benchmark + ground-truth comparison that finishes in seconds' command before optimizing, … (repos: 1, evidence: mattpocock/skills)
- topdown-microarch-analysis — When a CPU env sim is slow - Memory_Bound->DRAM_Bound means data layout (SoA, compression), Core_Bound->Ports means dependency chains/vectorization, Bad_Speculation means … (repos: 1, evidence: andikleen/pmu-tools)
- trace-critical-path-attribution — Optimize kernels 'on the path' first, not the longest-running kernel, to cut step time (repos: 1, evidence: facebookresearch/HolisticTraceAnalysis)
- tracy-optional-profiling-zones — Embed zero-cost profile zones in training loop stages that can stay always on. (repos: 1, evidence: google-deepmind/mujoco_playground)

### verification (38)
- reference-parity-test — For custom-kernel policy inference, keep CI comparing against a reference with small model fixtures. (repos: 17, evidence: JustVugg/colibri)
- allocation-budget-test — Pinning an environment step's allocation count as an upper bound in CI catches GC-spike regressions immediately (tracemalloc for Python, recompile … (repos: 4, evidence: OpenSourceAWE/VortexStepMethod.jl)
- cpu-build-of-gpu-source — Test kernel logic even in CI without GPUs. (repos: 3, evidence: ECLIPSE-AI4Science/gradsolve)
- negative-verification — Validate tfa's parity/gate checkers themselves with deliberately wrong kernels (constant return, recorded-value table, ignored NaN) (repos: 2, evidence: erkamyaman/rust-anything)
- reversible-marked-block-swap — Insert the optimized path without modifying original code and turn it off with one env var (repos: 2, evidence: EL4CTEO/fast-anything)
- bagged-ensemble-validation — Handle surrogate-model uncertainty with an ensemble. (repos: 2, evidence: nzolman/SINDy-RL_3DAirfoil)
- complex-step-derivative-check — Compare the entire differentiable pipeline against complex step in one pass (repos: 2, evidence: mdolab/pygeo)
- atomic-order-nondeterminism-budget — Separate a slow build flag for determinism checks from the fast default build (repos: 1, evidence: radarsimx/radarsimpy)
- beat-baseline-perf-test — Pin training-speedup changes in CI as a 'win rate/score beats baseline by a large margin' inequality, and track only drift … (repos: 1, evidence: the-dual-space/pysamoo)
- differential-fuzzing — After porting an env kernel, keep feeding random states/actions under a time limit and freeze divergence points as cases (repos: 1, evidence: erkamyaman/rust-anything)
- equivalent-param-remap-hook — When moving a trained policy into a restructured deployment module, convert parameters with a load hook and verify equivalence by … (repos: 1, evidence: apple-aiml-research/ml-ane-transformers)
- float-relative-tolerance-parity — For GPU kernel ports with different FMA/op order, judge by a user-set relative tolerance instead of 'bit-identical', and show that … (repos: 1, evidence: erkamyaman/rust-anything)
- formally-verified-profiler-core — Measurement tools can be wrong too, so pin the core computations (attribution, sampling) with property tests (repos: 1, evidence: plasma-umass/scalene)
- known-failures-ratchet — When landing a large kernel function by function, manage remaining mismatches as a shrink-only ratchet (repos: 1, evidence: erkamyaman/rust-anything)
- no-silent-skip-bench — In GPU training benchmarks and CI, prevent silently falling back to the CPU and passing when CUDA is not detected. (repos: 1, evidence: tangency-labs/fieldcraft)
- ood-confidence-mahalanobis — When using a learned surrogate sim in RL, filter out-of-distribution states by confidence to prevent reward hacking (inferred). (repos: 1, evidence: peterdsharpe/NeuralFoil)
- sdc-deterministic-replay-checksum — With deterministic training steps, tell hardware errors by re-running (repos: 1, evidence: ref/google)
- shadow-dual-run — During real training runs, shadow the new kernel on sampled steps and collect errors in a journal (repos: 1, evidence: erkamyaman/rust-anything)
- source-fingerprint-staleness — Mark previous recordings and kernel validation invalid when the original env code changes (repos: 1, evidence: EL4CTEO/fast-anything)
- static-batch1-shape-constraint — Add batch-1, static-shape and input-name checks to the board policy export script (repos: 1, evidence: DEEPX-AI/dx-compiler)
- unpaced-lockstep-seed-batch — Evaluation batches use deterministic seeds with wall-clock pacing off - getting reproducibility and speed together. Resources like fixed ports and … (repos: 1, evidence: onurtuncer/Hemerion)
- validation-case-folder — Keep environment validation cases in a data folder for automatic revalidation on code changes. (repos: 1, evidence: giovannicatalani/jax-rans)
- weekly-validator-node-quarantine — Block slow or failed devices from taking down everything via pre-checks. (repos: 1, evidence: ref/deepseek)
- ambiguity-fallback-exact-path — When adding a fast batch path, keep bit identity with prior results via ambiguity detection plus exact-path fallback to preserve … (repos: 1, evidence: hanruihua/ir-sim)
- bagging-ensemble-sparse-regression — Use inclusion probability of identified terms as uncertainty to judge surrogate model trust. (repos: 1, evidence: dynamicslab/pysindy)
- bootstrap-uncertainty-ranges — Judge whether the sample count is enough by the wobble of the dimension-reduction result. (repos: 1, evidence: mathLab/ATHENA)
- commit-bisection-regression — When training throughput drops, automatically bisect between the last good commit and now (repos: 1, evidence: pytorch/benchmark)
- coord-check-verification — A pre-flight check like a 'gradient check' that catches scaling bugs in minutes before width-scaling experiments. (repos: 1, evidence: microsoft/mup)
- deterministic-atomics-scatter-sort — Guarantee the same result for the same seed for RL reproducibility and regression tests, and turn it off in performance … (repos: 1, evidence: NVIDIA/warp)
- deterministic-per-particle-rng — Derive RNG for parallel rollouts from the entity id, independent of worker order, for reproducibility. (repos: 1, evidence: jxjo/Xoptfoil2)
- doc-snippet-regression-test — Run example code in skills/docs in CI so it does not rot (repos: 1, evidence: K-Dense-AI/scientific-agent-skills)
- dual-backend-env-switch — Allow forcing the fast path (GPU/native) and the reference path via env var so CI runs both, and make downgrades … (repos: 1, evidence: gfo-project/Gradient-Free-Optimizers)
- early-stopping-replay-audit — Before enabling early-stopping rules in real HPO, check against past training logs whether they would have killed the best model … (repos: 1, evidence: facebook/Ax)
- exact-op-precision-consistency — Before using approximate ops in RL sampling and evaluation paths, run comparison tests across batch sizes. (repos: 1, evidence: ref/anthropic)
- fd-step-size-ladder — For finite-difference gradients (system ID, design sensitivity), scan h and pick the flat region between truncation and rounding error. (repos: 1, evidence: GH-X-ST/Nausicaa)
- held-out-workload-variants — Check with hidden variant environments that a training-speedup technique is not tuned to a single environment. (repos: 1, evidence: mlcommons/algorithmic-efficiency)
- physics-divergence-guard — After speedups (large dt, FP32), surface divergence via exceptions/counters rather than passing silently (repos: 1, evidence: google-deepmind/dm_control)
- seeded-bit-reproducible-stochastic — Force seeds in Monte Carlo, MCMC, design optimization, and synthetic data so regression comparisons are possible. (repos: 1, evidence: alphabench/aeroid)

### precision (4)
- single-source-dual-precision — Train with the fp32 kernel and validate with the fp64 kernel from the same source, matching the reference to 1e-13. (repos: 2, evidence: juyoung020/jsbsim-f16-cuda)
- ulp-accuracy-tiers — Use la for activation functions, ha for accumulated physical quantities - pin error bounds in test comments (repos: 2, evidence: ARM-software/optimized-routines)
- amp-gradscaler-optional — When turning on AMP for large policy-network training, keep the unscale-before-clipping order. (repos: 1, evidence: meco-group/campd)
- eigh-fp64-fallback — Fast fp32 normally, expensive fp64 only on numerical failure. (repos: 1, evidence: NVIDIA-NeMo/Emerging-Optimizers)

### autotuning (1)
- analytic-search-space-pruning — When choosing kernel tiles, first bound shared memory = (BM·BK + BN·BK)·bytes·stages (repos: 2, evidence: iree-org/iree)

### convergence-control (1)
- nonfinite-guard-early-return — Put a guard in training/optimization loops that returns to the last good checkpoint when NaN is detected. (repos: 1, evidence: PatWie/CppNumericalSolvers)

### data-pipeline (1)
- elastic-deterministic-shuffle — Even when interrupted and resumed on preemptible (spot) GPUs, continue the same data order to keep training-curve reproducibility (repos: 1, evidence: mosaicml/streaming)
