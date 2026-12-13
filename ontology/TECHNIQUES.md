# Technique catalog (canonical)
This table is the single source of technique ids, categories, and canonical names. `tfa build` takes titles and categories for technique pages and index.json from here and appends new ids found only in repo records at the end (`tfa onto update` appends them from the work bundle's catalog rows). Reuse the existing id for the same technique; old ids live in ALIASES.md.

| id | category | one line |
|---|---|---|
| amdahl-split-timing | diagnose | Split physics vs total time, compute the Amdahl bound |
| layered-profiling | diagnose | Wall clock → Nsight Systems → Nsight Compute |
| effective-bandwidth-metric | diagnose | T_eff = bytes read and written / time, against the memcopy bound |
| thread-per-entity | kernel-structure | One thread = one entity |
| substeps-in-kernel | kernel-structure | Substep loop inside the kernel/scan, state resident in registers |
| megakernel-whole-solve | kernel-structure | One kernel for the whole solve instead of per-op kernels |
| warp-per-entity | kernel-structure | Large state: one warp per entity |
| lazy-auxiliary-compute | kernel-structure | Auxiliary work (collision, failure) only when needed |
| soa-layout | memory-layout | Per-field arrays, coalesced access |
| table-interp-search | memory-layout | Binary/uniform grid index search, shared axis index |
| fixed-capacity-buffers | memory-layout | Preallocation + atomic append + overflow flag |
| auto-dense-sparse | memory-layout | Auto-select dense/CSR by size |
| shared-memory-stencil-cache | memory-layout | Reused stencil inputs in shared memory and registers |
| register-cap-sweep | registers-occupancy | Register cap sweep |
| compile-time-dims | registers-occupancy | Dimensions and settings as compile-time constants |
| fp32-default | precision | FP32 default on consumer GPUs |
| relative-coordinates | precision | Local origin instead of large absolute coordinates |
| single-source-dual-precision | precision | Generate FP64/FP32 from one source |
| mixed-precision-refinement | precision | FP64 residual + FP32 iterations |
| fma-control | precision | Verification build with --fmad=false |
| compile-time-branching | divergence | Remove config branches via templates and static args |
| mask-instead-of-branch | divergence | where/masks for resets and multi-rate updates |
| fixed-step-integration | divergence | Fixed dt removes branches and tail latency |
| per-entity-early-exit | divergence | Converged entities drop out, only the rest continue |
| launch-coalescing | divergence | Many independent jobs in one launch |
| cuda-graph-capture | launch-sync | Capture and replay the step's kernel sequence |
| conditional-graph-nodes | launch-sync | Convergence loops as device-side conditional nodes |
| no-host-sync | launch-sync | Remove .item/.tolist/nonzero/print |
| side-streams | launch-sync | Independent stages on parallel streams |
| jit-whole-step | jit-compilation | JIT the whole step |
| static-args-recompile-guard | jit-compilation | Static args and caching prevent recompilation |
| vmap-batching | vectorization | Batch the entity axis with vmap |
| fused-obs-reward-reset | training-loop | Fused observation, reward, termination, and reset kernel |
| ic-pool-masked-reset | training-loop | Initial-condition pool + masked reset |
| staggered-episode-start | training-loop | Staggered episode phases |
| gpu-resident-rollout | training-loop | Rollout, GAE, and update resident on GPU |
| hotloop-dead-compute-removal | training-loop | Remove computation unused in rollout + contract test |
| prepare-feedback-split | training-loop | Precompute observation-independent work |
| codegen-from-model | codegen | Generate constants, tables, and kernels from model data |
| template-dsl-backends | codegen | Per-backend kernels from a template DSL |
| constant-matrix-autotune | codegen | Autotune kernel candidates with baked-in constant matrices |
| nvrtc-runtime-cache | codegen | NVRTC runtime compilation + disk cache |
| generator-safety-checks | codegen | Hash and residual checks on generated code |
| matrix-free-newton-krylov | linear-algebra | JVP-based matrix-free solve |
| factor-apply-split | linear-algebra | Separate preconditioner factorization from application |
| parallel-cyclic-reduction | linear-algebra | Cyclic reduction instead of sequential tridiagonal solve |
| small-block-elementwise | linear-algebra | Elementwise products instead of GEMM for small blocks |
| riccati-structure | linear-algebra | Riccati recursion + small-matrix kernels |
| partial-condensing | linear-algebra | Group horizon blocks |
| time-parallel-condensing | linear-algebra | Parallel split along the time axis |
| objective-based-convergence | convergence-control | Convergence judged on the target quantity (e.g. force) |
| world-axis-sharding | multi-device | Shard the entity axis across GPUs |
| halo-exchange-overlap | multi-device | Halo exchange + communication hiding |
| record-replay-adjoint | differentiation | Record forward dt and branches, fixed scan in backward |
| measure-warmup-batch-sync | measurement | Exclude warm-up, sync before and after the batch |
| matched-accuracy-benchmark | measurement | Compare at the same achieved error |
| report-health-with-speed | measurement | Report zero divergence and overflow alongside speed |
| result-changing-opt-gate | measurement | Judge result-changing optimizations by accuracy |
| bench-record-provenance | measurement | Record git revision and hardware as JSON |
| ci-perf-gate | measurement | Block regressions against fixed hardware |
| reference-parity-test | verification | Field-by-field comparison with a reference implementation |
| negative-verification | verification | Reintroduce bugs to verify the verifier |
| cpu-build-of-gpu-source | verification | Test a CPU build of the same kernel source |
| bit-determinism-test | verification | Bitwise comparison of two runs |
| validation-case-folder | verification | case/numerical/reference.json layout |
| adam-then-bfgs-polyalgorithm | algo-selection | Polyalgorithm for deterministic losses: coarse Adam, then BFGS to finish |
| adaptive-mesh-refinement | algo-selection | Adaptive mesh refined only where needed |
| algo-selection-optimize-vs-rootfind | algo-selection | Choose fsolve for square systems, otherwise SLSQP, for the mission solve |
| algo-variant-per-size | algo-selection | Separate kernel variants per message size and topology: all-pair packet / NVLS / rsag pipeline / zero-copy |
| alpha-beta-cost-model-select | algo-selection | Estimate a cost function (latency + size/bandwidth) per protocol and pick the best per size range |
| associative-scan-linear-recurrence | algo-selection | Linear recurrence as a block-parallel scan over the associative op (a,b)∘(a',b') = (a'a, a'b + b') (cub::BlockScan WARP_SCANS) |
| backend-partition-delegation | algo-selection | Heterogeneous task graph handing ops the NPU cannot run to ONNX Runtime CPU (useORT) |
| backend-priority-dispatch | algo-selection | Each backend checks input conditions (dtype, head dim, bias, device) via not_supported_reasons; pick the first passing backend in priority order |
| batch-size-kernel-switch | algo-selection | Small batch: matvec directly on compressed weights; large (training, prefill): dequantize once then cuBLAS matmul, switched at runtime |
| cell-list-binning | algo-selection | Cell hash → thrust::sort_by_key → load previous element hash into shared memory to write cellStart/cellEnd at boundaries |
| cheap-model-budget-matching | algo-selection | Choose the algorithm by objective cost (cheap = random/hill climbing, expensive = SMBO, many iterations = forests) |
| chunkwise-parallel-recurrence | algo-selection | Mamba-2 SSD: matmul (tensor cores) within chunks |
| coarse-probe-then-dense | algo-selection | Coarse 1° angle-of-attack scan, then a fine 0.25° scan around the maximum |
| comm-steps-bytes-table | algo-selection | Table of communication steps and bytes on the wire per algorithm; pick by network latency/bandwidth |
| conv-algorithm-variants | algo-selection | Multiple implementations of one layer (6-nested loop, im2col+GEMM nn/nt/tn/tt |
| cpu-default-small-models | algo-selection | Default device CPU since small models run fastest there (switch with NNODELY_DEVICE=gpu) |
| cpu-for-small-mlp-policy | algo-selection | CPU recommended for on-policy MLP policy training (warns on GPU) |
| delegate-to-native-library | algo-selection | Delegate non-dominated sorting and hypervolume to a C library (moocore), own code only outside its limits |
| dense-output-root-search | algo-selection | 1D minimization (Brent) on dense-output interpolation without re-integration |
| dual-backend-dispatch | algo-selection | numpy/CasADi dual-backend dispatch: one physics code for numeric and symbolic use |
| early-stop-partial-sort | algo-selection | Stop sorting once enough items are ranked (n_stop_if_ranked, n_fronts) |
| edge-hash-adjacency | algo-selection | Build adjacency in O(N) via vertex-pair hash (KA·a+KB·b) |
| encoder-auto-selection-timeboxed | algo-selection | Try candidate encodings within a time cap and auto-select the best encoder |
| fast-multipole-interaction | algo-selection | N-body particle interactions in O(N) via FMM (p=4, ncrit=50, θ=0.4) |
| fast-vs-complete-analyzer | algo-selection | Exact analyzer and fast approximate analyzer, chosen by size |
| fsal-reuse | algo-selection | FSAL (reuse the last stage f as the next step's first stage) |
| golden-section-1d | algo-selection | 1D golden-section search |
| gp-hedge-portfolio | algo-selection | Portfolio picking among acquisition functions by softmax gain |
| grid-conv-for-irregular-tpu | algo-selection | On TPU, place particles in voxel cells (one per cell, center offset stored) and compute neighbor displacements with (separable) convolutions |
| gumbel-sequential-halving-search | algo-selection | Sample Gumbel-top-k candidates at the root and allocate simulations by sequential halving → policy improvement with few simulations |
| halving-doubling-allreduce | algo-selection | Recursive vector halving and distance doubling (reduce-scatter) + reverse all-gather: all-reduce in 2·lg(P) steps |
| harmonic-balance-periodic | algo-selection | Solve periodic steady response by harmonic balance (Fourier coefficients) instead of time marching |
| ipopt-options-tuning | algo-selection | IPOPT adaptive mu + fast_step_computation, optional CasADi jit and expand |
| layernorm-pqn-no-replay | algo-selection | PQN stabilized by LayerNorm + Q(λ) + many parallel envs, no replay buffer or target network |
| linear-state-space-exact-sim | algo-selection | Convert linear structural systems to state space and integrate with lsim (exact discrete solution) |
| mass-matrix-form-selection | algo-selection | Auto-detect full RHS / full mass matrix / minimal mass matrix forms; numeric solve via numpy/scipy/user function |
| mixed-integer-de-then-polish | algo-selection | Mixed-integer spaces: seeded differential evolution, then local polish of continuous variables only |
| model-subset-selection | algo-selection | Exhaustive search over model subsets to pick the minimum-variance combination |
| on-policy-distillation-cheaper-than-rl | algo-selection | Small models: on-policy distillation from a large model instead of RL |
| order-vs-stepsize-tradeoff | algo-selection | Treat work as f-evaluation count; choose the order maximizing h at the tolerance (practically 3rd to 9th order) |
| paired-explicit-rk | algo-selection | Multirate integration with PERK (paired explicit RK) built by stability-polynomial optimization |
| pivoted-qr-greedy-selection | algo-selection | Greedy sensor (row) ranking with a single column-pivoted QR |
| point-octree-neighbor-query | algo-selection | Point octree for proximity checks on insertion candidates |
| polyalgorithm-warm-retain | algo-selection | Static-tuple polyalgorithm ladder escalating fast quasi-Newton → robust trust region, remembering the successful algorithm (retain_best) |
| problem-class-algorithm-dispatch | algo-selection | Automatic default algorithm (solve(prob) without alg) and solvers by stiffness |
| prune-then-einsum-contraction | algo-selection | Prune barren nodes and reduce evidence before querying, then run variable elimination as einsum contraction with the opt_einsum greedy path |
| scalar-residual-bracketed-root | algo-selection | Reformulate coupled induction-factor iteration as a 1-variable residual in inflow angle φ, bracket by quadrant, then Brent root find (guaranteed convergence) |
| semicoarsening | algo-selection | Multigrid coarsening halving each axis separately; thin plates keep in-plane levels and brick cells re-integrate KE |
| sequential-thresholded-least-squares | algo-selection | Ridge regression → zero small coefficients → refit remaining columns, stop when the support set is stable |
| sorted-vocab-prefix-sharing | algo-selection | Sort vocabulary lexicographically; keep parser state for the longest common prefix (LCP) with the previous token and only roll back and rematch the rest |
| spectral-poisson-fft | algo-selection | Direct Poisson solve with FFT/DCT/DST for periodic/Dirichlet/Neumann boundaries |
| strassen-cost-gated-recursion | algo-selection | Recurse one Strassen level only when a memory read/write cost model says it pays |
| stratified-resampling | algo-selection | Stratified resampling |
| threshold-filter-radix-topk | algo-selection | Drop values at or below threshold T, append the rest to a candidate buffer; when it exceeds k+B2, radix select down to k and update T |
| two-stage-gradient-then-simplex | algo-selection | SLSQP (gradient) then Nelder-Mead (penalty) polish from that solution |
| winograd-tile-selection | algo-selection | Choose Winograd F(2,3)/F(4,3)/F(6,3), im2col-GEMM, or direct convolution by channel count and options |
| actor-learner-device-split | async-pipelining | Sebulba: split 8 TPU cores per host into actor and learner cores, trajectories sent device to device |
| async-nonblocking-env-polling | async-pipelining | Poll remote envs non-blocking, process only ready ones, short sleep when none are ready |
| async-output-copy-stream | async-pipelining | Launch sampled tokens with copy_to_host_async and proceed to the next step; detokenize on a separate thread one step late |
| async-prefetch-offloaded-activations | async-pipelining | Keep CPU-offloaded calibration intermediates in pinned memory and |
| async-prefetch-overlap | async-pipelining | Background thread runs next(dataloader) + non_blocking H2D on a dedicated stream |
| async-producer-semaphore-pipeline | async-pipelining | Split the producer Func into a separate task synchronized with the consumer by semaphore (overlap production and consumption, failure propagation via the task system) |
| async-rollout-off-policy | async-pipelining | Sample and train concurrently with sampling_steps_ahead (max policy lag), lag logged as async/staleness_* |
| async-submit-callback-ring | async-pipelining | Submit inputs continuously with RunAsync, receive completions via callback; bufferCount buffers set the in-flight depth (pipeline depth) |
| async-tile-generation-cache | async-pipelining | Generate terrain quadtree tile meshes and colliders on AsyncComputeTaskPool, DashMap cache |
| bucketed-weight-broadcast-pipeline | async-pipelining | RL weight sync splitting weights into buckets, overlapping H2D, broadcast, and engine reload with double buffering |
| deferred-weight-grad | async-pipelining | Split backward into input grad (B) and weight grad (W), queue W and run it in bubbles (zero bubble) |
| double-buffered-sampling | async-pipelining | Split envs into buffer groups; a pthread per group alternates policy forward → D2H → OpenMP env step → H2D |
| double-slot-copy-compute-overlap | async-pipelining | Staging copies on a separate stream with two alternating slots, so step w's copy only conflicts with w-2's compute; even/odd events enforce order |
| epilogue-pipelining | async-pipelining | Split the accumulator into epi_tile pieces, alternate between 2 SMEM slots, store to GMEM asynchronously via TMA |
| event-fence-async-chaining | async-pipelining | Return output buffers with sync events attached; the next GPU/NPU stage waits on the event without a host wait |
| fine-grained-tma-gemm-pipelining | async-pipelining | Split a large K block (64x576) into 9 TMA loads (64x64), starting GEMM as each piece arrives |
| intra-warpgroup-softmax-gemm-overlap | async-pipelining | Two-stage pipeline within a warpgroup: issue iteration n's QK^T GEMM and n+1's PV GEMM asynchronously, softmax in between |
| l2-bulk-prefetch | async-pipelining | Prefetch soon-needed weight and KV ranges into L2 with cp.async.bulk.prefetch.L2 |
| layer-offload-dual-stream | async-pipelining | Per-layer CPU offload: compute and load streams with events overlap layer i compute with layer i+1 upload and layer i-1 release, first block resident |
| loop-unroll-double-buffer | async-pipelining | Unroll known-trip-count loops 2x (peel the first iteration if odd) to double-buffer inputs and outputs across iterations |
| modulo-scheduled-loop-pipelining | async-pipelining | Generic software pipelining (scf.for): assign stage numbers to loop body ops and rewrite into prologue, steady state, epilogue |
| multistage-async-copy-pipeline | async-pipelining | Preload num_pipeline_stages-1 tiles with cp.async (commit/wait_group) |
| overlap-cpu-schedule-gpu-forward | async-pipelining | CPU post-processes while the GPU runs forward(N) and sample(N) |
| oversample-partial-rollout | async-pipelining | Oversample more groups than needed, abort the rest once enough finish, save prefixes to continue in the next rollout |
| page-prefetch-schedule | async-pipelining | Know the epoch order ahead, compute each page's first and last use batch for slot reuse + prefetch 3 batches ahead |
| parallel-collect-train-threads | async-pipelining | Off-policy (SAC/TQC): experience collection and gradient updates on two concurrent threads |
| partial-rollout-resume | async-pipelining | Fixed rollout token budget; unfinished long trajectories stay buffered and continue in the next iteration |
| register-double-buffer-ps2r | async-pipelining | Double-buffer smem→register loads too (RA/RB[reg_load_idx]) to overlap with mma |
| render-thread-decoupling | async-pipelining | Separate physics step and rendering (GUI, offscreen camera) into threads, sync frame requests with a data mutex + binary semaphore |
| seamless-rollout-continuous-async-reward | async-pipelining | Continuous rollout + async reward computation + early stop removes GPU idle in dynamic sampling |
| seesaw-split-output-schedule | async-pipelining | When the output matrix exceeds one warpgroup's registers, split it left/right and have two warpgroups alternately update 2 KV blocks (seesaw schedule) |
| smem-double-buffering | async-pipelining | Two-stage smem buffer with half the threads loading and half computing |
| streaming-ppo-chunks | async-pipelining | Run value forward, policy forward, GAE, and policy backward per finished rollout chunk, one optimizer step at the end |
| tma-cache-hint-evict-first | async-pipelining | TMA 1D bulk async copy (cp.async.bulk) + mbarrier completion + L2 cache hints (evict_first on load, evict_normal on store) |
| tma-multicast-cluster | async-pipelining | Read shared A/B tiles once via TMA multicast within a thread block cluster |
| trace-based-param-prefetch | async-pipelining | ZeRO-3 records submodule execution order on the first step, then issues parameter all-gathers early (prefetch_bucket_sz) from that trace |
| warp-specialized-pingpong | async-pipelining | 1 memory warpgroup + 2 compute warpgroups; compute threads split RHS columns and share LHS, accumulators created only inside compute_context |
| warp-specialized-producer-consumer | async-pipelining | Triton TensorDescriptor (TMA) load/store + warp_specialize K loop + config pre-pruning |
| dsa-lightning-indexer-topk | attention-kernels | FP8 indexer with few heads scores q·k after ReLU as a head-weighted sum, keeps only top-k (2048) keys per query for main attention |
| fixed-split-size-kv-decode | attention-kernels | In split-KV decoding fix the split size instead of the split count (e.g. KV 1000 → 256×3 + 232) |
| gqa-head-packing | attention-kernels | In decode attention stack the Q heads sharing one K/V head (GQA group) along the MMA M axis to use tensor cores |
| hybrid-linear-softmax-attention | attention-kernels | One softmax layer per 7 lightning (linear) attention layers (1/8), intra-block left-product and inter-block KV-state right-product |
| native-sparse-attention-three-branch | attention-kernels | Train three-branch sparse attention from scratch: compressed (l=32,d=16), selected (block 64, 16 blocks), sliding window (512) |
| online-softmax-flash-tiling | attention-kernels | FA3-class attention written with tile ops (row_max, sub_row, exp2, mul_row, div_row), folding log2e*scale constants |
| quantized-kv-flash-decode | attention-kernels | For quantized (q4/q8/fp8) KV cache, quantize Q to int8 for integer KQ dot products, online softmax in registers |
| split-kv-flash-decoding | attention-kernels | Split long KV across CTAs producing partial softmax (max, sum), merged at the end (multi-block, flash-decoding) |
| analytic-search-space-pruning | autotuning | Prune the GEMM tile search space by register capacity (max output tile), shared memory (max K tile, stages), and ridge point vs arithmetic intensity (warp count) |
| analytic-sm-qp-count | autotuning | Compute SM and QP counts for communication kernels analytically from topology and traffic (no autotuning) |
| analytic-tile-cost-model | autotuning | Estimate cycles per candidate tile/cluster from L1/L2 bytes moved and wave efficiency, pick the minimum (tuning without measurement) |
| autotune-config-sweep | autotuning | Per-architecture, per-type tuning policies (threads_per_block |
| autotune-dispatch-cache-file | autotuning | Save Triton autotune winners to a shared file reused by later runs and all ranks (rank union recorded per checkpoint) |
| autotune-neighborhood-search | autotuning | Autotune a new size bucket by measuring only candidates that change 1-2 parameters from measured neighbor-bucket winners |
| autotuning-codegen-per-device | autotuning | Generate kernel candidates (tile, group size) with TVM, measure on the target device, ship per-device/per-model results (kcfg.ini, kernels.cc) |
| benchmark-gated-fusion | autotuning | Compile and measure fusion candidates, fuse only when faster (including template epilogues) |
| coordinate-descent-autotune | autotuning | Start from the best heuristic config, step block size, warps, and stages one axis at a time, move only on ≥0.1% speedup |
| cost-model-kernel-selection | autotuning | estimate_cycles = MAC/kernel_macs_cycle + packing bytes/prepare_bytes_cycle + merge bytes/merge_byte… |
| differential-evolution-autotune | autotuning | Differential evolution (population 40 over a config space derived from one kernel (block, loop order, L2 group, unroll, warp specialization, stages, multi-buffering, indexing, PID mapping) |
| kernel-variant-tuning-knob | autotuning | Select among arithmetically identical kernel variants (HalfSweep/FullSweep/FullSweepGlobal) via config |
| learned-cost-model-beam-search | autotuning | Coarse-to-fine beam search making one schedule decision at a time, partial states scored by a small neural cost model (loop-nest stats as features), random dropout for diversity |
| learned-cost-model-evolutionary-tuning | autotuning | Generate schedule candidates by evolutionary search (mutation), rank with an XGBoost cost model, measure only top + ε-greedy random, retrain the model on measurements |
| measured-beam-search-early-stop | autotuning | Compile kernel optimization action candidates (upcast, local, TC, padto) in parallel in a process pool (10 s timeout, 3000 uop cap) |
| measured-plan-search | autotuning | Planner evaluates candidate decompositions by actual run time (measure_execution_time) |
| microarch-tuned-kernel-variants | autotuning | Assembly for in-order Cortex-A53: split 128-bit loads into 64-bit LDR + INS to dual-issue with FMLA |
| parameter-axis-sweep | autotuning | Auto-benchmark the Cartesian product of value, power-of-two, and type (template instance) axes, reporting throughput (GB/s, elem/s) |
| per-arch-measured-tile-table | autotuning | Per-GPU-generation (Ampere, Blackwell, RDNA, CDNA, Pascal) table of thread, occupancy, tile, and stream-k settings by quantization format × column count |
| ram-budget-autotune-workers | autotuning | Sample a few elements for average size; RAM budget / size sets worker count and prefetch buffer size |
| rebenchmark-suspicious-finalists | autotuning | Measure quickly during search, then re-measure only the top candidates (default 8) with standard repetitions in a separate worker process to filter lucky configs |
| runtime-autotune-in-custom-call | autotuning | Put compiled kernels for all autotune configs in one custom call, measure on device at first run and pick; pass sizes for input-output aliased buffers to restore overwrites during measurement |
| wave-quantization-tile-select | autotuning | Pick shapes aligned for tensor cores (multiples of 128B/element size), output-tile (128x256) multiples, and tile counts that are multiples of the SM count (full last wave) |
| allocator-aware-chunking | cache-blocking | Trace in 65536-ray chunks so arrays stay under the OS allocation threshold (about 1 MB VirtualAlloc on Windows) |
| analytical-cache-blocksize-model | cache-blocking | Compute SVE block sizes analytically from cache associativity (W), set count (N), line size (C): kc = floor((W_L1-1)/(1+nr/mr))·N_L1·C_L1 |
| cache-resident-ray-blocks | cache-blocking | Split rays into 256-ray blocks, keep buffers in L1/L2 while a block passes all faces, final propagation right after each 16384 batch |
| cache-size-tile-selection | cache-blocking | Read L1/L2/L3 and per-core L3 share via queryCacheSizes to size kc (mr×kc lhs + kc×nr rhs + result block in L1) |
| five-loop-gemm-blocking | cache-blocking | GotoBLAS/BLIS five-loop nest: jc(nc |
| fractal-block-traversal | cache-blocking | Fractal Z/U block traversal when the working set exceeds local cache, Hilbert curve order when it exceeds last-level cache |
| gemm-operand-packing | cache-blocking | Pack A once into L2 (ICOPY), pack B in 3*UNROLL_N column slivers (OCOPY) and call the kernel immediately |
| hierarchical-tiling-block-warp-thread | cache-blocking | Three-level tiling: block tile (smem) → warp tile → thread tile (register outer product) |
| l2-tile-rasterization-swizzle | cache-blocking | Reorder program ids in GROUP_SIZE_M groups (tl.swizzle2d) so consecutive blocks share A row tiles, raising L2 hit rate |
| layer-condition-cache-prediction | cache-blocking | Analytically predict hit/miss per cache level from stencil reuse distance and cache size (layer conditions) |
| multi-level-tiling-sketch | cache-blocking | Split spatial axes S and reduction axes R in multiple levels like "SSSRRSRS" mapped to block, vthread, thread, register |
| sliding-window-recompute-elimination | cache-blocking | In a serial loop skip producer values computed by earlier iterations and compute only new parts (warm-up guard in consumer-first order) |
| small-matrix-no-pack-path | cache-blocking | sup (small/unpacked) path: if any of m,n,k is below the threshold (MT/NT/KT=201), skip packing and use a dedicated kernel on the original strides |
| smem-promotion-subview | cache-blocking | Promote operand subviews of tiled linalg ops to fast-memory (shared memory) buffers with inserted copies |
| tiled-inverse-bit-identical | cache-blocking | Cache-friendly panel (tiled) inverse preserves the original dot-product and column dependency order for bit-identical results |
| weight-vs-activation-parallel-unpack | cache-blocking | Choose by batch size between activation-parallel (amortize 2-bit weight unpacking over many activation rows) and weight-parallel (many weight rows per call) |
| ad-tape-codegen-compiled-lib | codegen | Generate C source from a CppAD tape, evaluate as a dynamic library compiled with -Ofast |
| algorithm-schedule-separation | codegen | Separate algorithm definition from execution schedule (tile, vectorize, parallel, compute_at, store_at) to try many schedules with unchanged accuracy… |
| autotune-runtime-feedback | codegen | Feed measured time, registers, and spills of the previous candidate back into the autotune candidate generator |
| build-mode-optimization-flags | codegen | Per-build-mode optimization flags (standard -O1, release -O3, release_native -O3 -march=native) |
| compiled-hotspot-with-python-fallback | codegen | Register Cython (C++) and pure Python versions of hot functions under the same name, auto-selected |
| constant-folding-functions | codegen | Replace constant-argument ops in XML function trees with constants at load time + value cache |
| cse-symbolic-codegen | codegen | Common subexpression elimination at function generation (cse option, N log N), then evaluate or generate code |
| cuda-device-rust-nvptx-link | codegen | Experimental cuda-device: no_std Rust device functions via rustc --target=nvptx64-nvidia-cuda to PTX → ptxas cubin |
| cython-unchecked-indexing | codegen | Disable Cython bounds, negative-index, and zero-division checks + C++ vector |
| dag-scheduled-codelet-generator | codegen | genfft: fixed-size DFT as an expression DAG with algebraic simplification, hash-based CSE, and recursive DAG partition scheduling into register-friendly straight-line code |
| daveml-to-code | codegen | Convert DAVE-ML aero data and equations to Python modules (tables via ndsplines interpolation) |
| executor-priority-dispatch | codegen | Claim each trace op by executor priority (dedicated kernel executors first, then fusion executors, always-executor last) |
| expression-dag-to-flat-tape | codegen | Lower an expression DAG (arena, u32 ids, child<parent invariant) to a fixed-size instruction tape + one scratch buffer + constant pool and interpret |
| fusion-superoptimizer-search | codegen | Enumerate three-level kernel/block/thread graphs (μGraph) to find mathematically equivalent fused kernels, verified by probabilistic equivalence checks |
| generated-simd-kernel | codegen | Mass-generate MR×NR, ld64/ld128, acc2/acc4 variants from xngen templates (.c.in/.S.in), pick by benchmark |
| graph-to-c-static-workspace | codegen | Generate C from a graph with preallocated arg/res/work structs, no malloc |
| model-codegen-compiled-solver | codegen | Generate EKF observation Jacobians, innovation variance, and Kalman gain as C++ template functions from symforce expressions (CSE, op-count comments) |
| native-c-abi-kernels-numpy-reference | codegen | NumPy implementation as definition, C kernels as accelerator: versioned C ABI, ctypes loading, fall back to reference without a compiler |
| rule-based-schedule-fallback | codegen | Hand-written rule optimization: tensor cores first (pad if shapes don't fit) |
| runtime-jit-asm-kernel | codegen | Encode machine code directly per GEMM descriptor (M,N,K,ld,dtype,flags) with m_blocking×n_blocking accumulators, fully unrolled ("build once |
| selective-op-build | codegen | Register and link only kernels in the operator list extracted from the model (smaller binary) |
| shape-range-kernel-dispatch | codegen | Generate different schedules per symbolic (batch) range (GEMV for batch 2/4, Matmul above) and branch with a thread-invariant If inside the kernel |
| symbolic-jacobian-codegen | codegen | Generate code for symbolic analytic Jacobians + sparsity pattern (pattern taken directly from the tearing graph) |
| symbolic-prior-model-casadi | codegen | Generate continuous/discrete dynamics, Jacobians, and cost Hessians as functions from a CasADi symbolic model |
| template-source-codegen-exec | codegen | Generate Python source (for loop + linear_indices.append) for index template constraints once, exec it, reuse for all indices |
| all-to-all-megabatch-unshard | communication-overlap | Gather and distribute sharded matrix batches with one all-to-all, each rank computes a different whole matrix |
| bf16-grad-reduce | communication-overlap | Gradient reduce in BF16 and parameter gather in FP8 to cut DP traffic (numerical care for ring algorithms at DP≥128, SHARP is safe) |
| bucketed-grad-reduce-overlap | communication-overlap | Contiguous parameter and gradient buffers, async reduce-scatter/all-reduce issued per bucket as soon as its gradients are ready |
| collective-combine-threshold | communication-overlap | Tune combine threshold bytes for all-gather/reduce-scatter/all-reduce |
| collective-matmul-ring-overlap | communication-overlap | AsyncTP: decompose TP all-gather/reduce-scatter into chunks overlapped with GEMM via symmetric memory (micro-pipelining) |
| collective-pipeliner-next-iter | communication-overlap | In a layer while-loop push collectives to the next iteration to overlap with all of the next layer's compute (loop peeling) |
| comm-compute-reorder | communication-overlap | Compiler scheduler hoists collectives and delays waits to overlap with independent compute (stops if peak memory grows) |
| comm-fused-tile-scheduler-local-first | communication-overlap | Rotate AllGather+GEMM tile order to start from the local rank's shard (arrival order = compute order) |
| comm-sm-budget-warp-specialized-a2a | communication-overlap | All-to-all kernel limited to 20 of 132 SMs (10 channels) with warp specialization (IB send, IB→NVLink forward, NVLink receive warp counts tuned dynamically) |
| communication-overlap-streams | communication-overlap | Overlap all-gather copies (dedicated memcpy stream) with per-rank matmuls (alternating two compute streams) |
| copy-engine-collective-matmul-decompose | communication-overlap | Async TP: split all-gather+matmul into per-peer chunk matmuls, transfers via SymmetricMemory + cudaMemcpyAsync |
| cpu-issued-rdma-zero-sm-comm | communication-overlap | CPU thread issues RDMA PostSend so communication uses zero GPU SMs |
| cross-layer-fsdp-prefetch | communication-overlap | Turn scan into a custom_vjp pipeline that all-gathers W(k+1) during layer k compute |
| ddp-no-sync-grad-accumulation | communication-overlap | During gradient accumulation sync DP gradients only on the last microbatch (no_sync / set_requires_gradient_sync) |
| deferred-epilogue-overlap | communication-overlap | Issue communication first, run the epilogue (copy, reduction) at the wait where the result is needed |
| deferred-grad-reduce-scatter | communication-overlap | Pass layer k's gradient reduce-scatter through the scan carry to overlap with layer k-1 recompute + VJP (peak 4 layers) |
| domino-ep-microbatch-overlap | communication-overlap | Feed several same-shape microbatches into one MoE layer call and alternate them stage by stage |
| dp-allgather-prefetch-rs-per-chunk | communication-overlap | Prefetch ZeRO all-gather at iteration start overlapped with data loading, reduce-scatter immediately after each model chunk's backward |
| dual-microbatch-comm-overlap | communication-overlap | Split the device batch into mb0/mb1 and interleave one microbatch's EP token dispatch/combine with the other's attention and expert compute in 8 stages |
| ep-etp-token-group-overlap | communication-overlap | Separate ETP and EDP groups for MoE, overlapping all-to-all with expert compute per token group |
| ep-overlap-more-warmup-microbatches | communication-overlap | More warm-up microbatches in interleaved 1F1B to overlap EP all-to-all with compute, and wgrad split to overlap PP communication |
| explicit-reshard-to-collectives | communication-overlap | Insert explicit reshards where propagated operand sharding differs from what the op needs, and |
| flat-grad-single-allreduce | communication-overlap | multi_gpu_grad_sync='flat_allreduce' selects a flat-gradient all_reduce instead of DDP |
| fp8-weight-allgather | communication-overlap | In FSDP stack same-shape weights into one tensor to compute per-block FP8 scales at once |
| fsdp-prefetch-limit-allgathers | communication-overlap | FSDP backward_prefetch=BACKWARD_PRE + limit_all_gathers + bf16 MixedPrecision + HYBRID_S… |
| gdr-rdma-swap-in | communication-overlap | Fine-grained H2D copies like KV blocks via GPUDirect RDMA NIC instead of the CUDA copy engine |
| generator-async-comm-overlap | communication-overlap | Use Python generator yield as communication points to interleave compute and communication across batches |
| gpu-initiated-rdma | communication-overlap | Expert-load allreduce via in-kernel NVSHMEM putmem_signal instead of torch.distributed |
| hierarchical-2d-all-to-all | communication-overlap | 2DH all-to-all: gather within a node (NVLink) first, then one large message across nodes |
| latency-hiding-scheduler | communication-overlap | LIBTPU flags: async collective fusion |
| low-precision-communication | communication-overlap | FP8-quantized reduce-scatter: FP8 with per-row scales |
| low-rank-compressed-dp-sync | communication-overlap | Sync only low-rank matrices instead of the data-parallel gradient all-reduce (PowerSGD family, same result) |
| moe-comm-gemm-reschedule-hfusion | communication-overlap | Reorder MoE layer0 tiles along M and layer1 along N + horizontally fuse communication-only CTAs (Comet) |
| nvls-multimem-reduce | communication-overlap | Reduce in the switch with NVSwitch multicast multimem.ld_reduce (NVLS) |
| optimizer-comm-schedule-overlap | communication-overlap | Explicitly order per-bank reduce_scatter → update → all_gather inside the optimizer step, interleaving sparse row exchange to overlap communication |
| p2p-weight-transfer-elastic-join | communication-overlap | Newly joined inference instances receive weights from existing instances' CPU via RDMA P2P (Mooncake transfer engine) |
| planned-cross-sharding-param-sync | communication-overlap | Build the weight sync plan between differently sharded training and inference once at init, verify, reuse every iteration |
| pod-level-dp-chunked-dcn-flows | communication-overlap | 12-way model x 256-way FSDP within a pod, 2-way DP across pods; split host 1:1 gradient transfers into small chunks and multiple flows to ease DCN congestion |
| reduce-scatter-in-gemm-epilogue | communication-overlap | Write tile results directly to the owning rank's buffer from the GEMM epilogue (fused GEMM+ReduceScatter) |
| shard-to-shard-reshard-refit | communication-overlap | M-to-N reshard refit: training ranks send only their shard, generation ranks receive only the bytes of their (differently parallelized) shard |
| sliced-step-fifo-pipeline | communication-overlap | Split buffers into an NCCL_STEPS-slot FIFO with head/tail credits for a per-slice pipeline |
| sparse-delta-weight-sync | communication-overlap | Send only positions (int32) + values of elements changed since the last sync, with a hash checksum |
| sparsecore-collective-offload | communication-overlap | Offload collectives to SparseCore (v7x), pinning EP token traffic to SC0 and FSDP to SC1 for separate queues |
| streaming-diloco-fragment-sync | communication-overlap | Split the model into fragments synced (outer) at different offsets, applied on a separate stream sync_delay steps late to overlap with compute |
| tile-centric-comm-primitives | communication-overlap | Per-tile wait/consume_token/notify as compiler primitives (communication dependencies expressed as data dependencies) |
| tile-flag-spin-wait-in-gemm | communication-overlap | GEMM producer warps spin on per-chunk system flags with ld.acquire.sys before TMA loads |
| tp-batch-split-overlap | communication-overlap | Domino: split the batch into independent pieces, overlapping one piece's TP communication with another's compute |
| tp-comm-wgrad-overlap | communication-overlap | In backward launch input all-gather / dgrad reduce-scatter async first and run dgrad and wgrad GEMMs meanwhile |
| batched-raycast-shared-cast | contact-collision | Batch-intersect all lidar beams of an env at once; the first requesting sensor casts, others read results |
| bounding-circle-three-edge-test | contact-collision | Circular bodies test the circumcircle first; entering from outside, check only 3 polygon edges around the entry angle (proven by theorem) |
| collision-function-grouping | contact-collision | Group geom pairs by key (type1, type2, mesh size, etc.) and vmap per collision function |
| contact-reduction-slots | contact-collision | Reduce thousands of mesh-pair contacts to a representative subset via (normal bin × 2D extreme direction) + per-bin max depth + per-voxel max depth slots |
| gpu-friendly-model-variant | contact-collision | GPU sim model variant: primitive colliders instead of meshes, convex hull vertex cap (maxhullvert=32), elliptic → pyramidal cones, reduced impratio and condim |
| island-sleeping | contact-collision | Island sleeping (excluded once velocity stays below a threshold for a while) |
| pairwise-vmap-masked-forces | contact-collision | Compute n×n pairwise collision forces with nested vmap, zeroing idx_b<=idx_a and non-colliding pairs via select |
| sap-newton-exact-line-search | contact-collision | Solve SAP contact with convex Newton + exact/backtracking line search, skipping factorization if the initial guess has converged |
| single-query-batched-collision | contact-collision | One STRtree query + one vectorized intersects instead of a spatial-tree query per body |
| acceptance-ratio-trust-region-autotune | convergence-control | Pure function auto-tuning the proximal (trust-region) weight from the actual/predicted reduction ratio in 4 bands |
| adaptive-proposal-scaling | convergence-control | Auto-tune proposal covariance by acceptance rate |
| adaptive-tempering-ess-bisection | convergence-control | Choose the next tempering exponent by bisection toward a target ESS |
| alm-penalty-tolerance-schedule | convergence-control | Augmented Lagrangian/penalty outer loop: penalty ×5, inner tolerance tightened gradually ε←max(ε, βε) |
| anderson-acceleration | convergence-control | Anderson-accelerated fixed-point iteration only on connections closing algebraic loops (ConnectionBooster) |
| bcl-tolerance-schedule | convergence-control | BCL-style tolerance and penalty schedule for the augmented Lagrangian outer loop |
| bounded-search-budget | convergence-control | Cap jobs tested and time per cycle (bf_max_job_test=500, bf_max_time) |
| compute-budget-profile-ladder | convergence-control | Adaptive MPC load control: drop to a lighter candidate-count profile when planning exceeds budget, step back up below 45 % of budget |
| converged-quantity-triggered-refinement | convergence-control | Move to the next resolution when outputs of interest (CD, CL) are within 1 % relative of the previous 2 levels (max level cap) |
| decision-variable-scaling | convergence-control | Optimize in a dimensionless space with parameters divided by initial magnitudes (diff_step and bounds in the same space) |
| defect-and-change-tolerance | convergence-control | Terminate on both residual and solution-change criteria |
| early-stop-condition | convergence-control | Early stop on loss/complexity condition (user Julia function), timeout and max_evals budgets |
| eisenstat-walker-inexact-newton | convergence-control | Eisenstat-Walker forcing term adaptively loosens Krylov linear solve tolerance to the nonlinear residual |
| embedded-rk-fsal-dense | convergence-control | Dormand–Prince embedded error + FSAL + dense output |
| eval-budget-domain-error | convergence-control | Handle evaluation budget and domain errors as explicit exceptions |
| eval-budget-sampler-selection | convergence-control | Switch sampler type by time budget and evaluation-count budget |
| event-root-finding | convergence-control | Detect event function sign changes, then locate the exact discontinuity time with brentq |
| exploration-decay-schedule | convergence-control | Decay exploration coefficients (UCB kappa, EI xi) |
| f32-noise-aware-tolerance | convergence-control | Include the fp32 noise floor (_ALPHA_NOISE_EPS × /q1/) in convergence tolerance to avoid futile iterations on an unreachable gtol |
| failed-eval-penalty-value | convergence-control | Failed or diverged sims get a large objective (value_if_failed) so evolution culls them |
| gradient-history-step-adapt | convergence-control | Step ×1.25 when consecutive gradient directions agree, ÷1.15 when they flip |
| gradient-projection-correction | convergence-control | After inference, a few projection correction steps along the gradient of constraint-violation energy |
| hp-mesh-refinement | convergence-control | hp-adaptive mesh refinement from interval-midpoint residuals (collocation) |
| instability-fix-ladder | convergence-control | Instability remedy order: raise lr 5-10x to confirm instability → warmup |
| jacobian-column-equilibration | convergence-control | Equilibrate numeric coordinates by Jacobian column norms (monotonically decreasing factors) |
| layered-termination-criteria | convergence-control | Gradient, objective, and step-size convergence + persistence (consecutive satisfied count) + stop on trajectories overlapping the same point |
| levenberg-regularization-schedule | convergence-control | Regularization μ ×10 up / ÷5 down by step length |
| limit-solve-time | convergence-control | Cap solver max time at the sample period Ts |
| lipschitz-backtracking-step | convergence-control | Initial γ from a local Lipschitz estimate, backtrack L×2, γ÷2 on descent-condition violation |
| log-space-damped-newton | convergence-control | Update moles and temperature in log space with an analytic damping factor lambda from major/trace species change caps, ensuring positivity without line-search re-evaluation |
| lr-sweep-max-steps-estimate | convergence-control | Initialize max_train_steps with the step count of the fastest run that perfectly fits the training set in a constant-lr grid sweep |
| lr-warmup-weighted-averaging | convergence-control | Weight averaging by (k+1)^r · lr_max^p, reducing early warm-up iterations' contribution |
| multi-criteria-adaptive-dt | convergence-control | Choose dt as the minimum of several physical limits |
| multi-solver-multi-guess-fallback | convergence-control | Sequential retries over multiple initial guesses x multiple solvers |
| noisy-solver-fd-trim-settings | convergence-control | Trim coupled with iterative CFD uses large FD steps (epsfcn 1e-3 |
| nonfinite-guard-early-return | convergence-control | On NaN/Inf return the last finite state to prevent endless iteration |
| nonfinite-update-skip | convergence-control | skip_not_finite/skip_large_updates: detect NaN, Inf, and huge updates with an on-device boolean and skip just that step |
| optimal-hard-threshold-rank | convergence-control | Auto-select POD rank via Gavish–Donoho optimal hard threshold and energy ratio |
| partial-convergence-acceptance | convergence-control | At max iterations accept partial convergence if most residual is in aero states and proceed (optional) |
| perturbed-retry-on-nonconvergence | convergence-control | Retry unconverged points with Re lowered 1%, detect outliers |
| ph-adaptive-grid-refinement | convergence-control | Per-interval error estimate, raise order by P = log(error/tol)/log(order) for p refinement, split intervals (h) on overflow |
| physical-sanity-early-abort | convergence-control | Flag unphysical solutions when max velocity exceeds 10x freestream (only after the startup transient) |
| physics-bounded-bracket | convergence-control | Physically bound the operating-point RPM bracket (max advance ratio → rpm_min |
| pi-step-controller | convergence-control | Time-clipping PI step-size controller (safety 0.95, factor 0.2-10, exponents 0.3/0.4) |
| pi-step-controller-learned-dtmax | convergence-control | PI error control + rejection history learns a stable dt cap (probe and back off) |
| pid-adaptive-dt | convergence-control | Divergence-error PID timestep control + halve dt on non-finite (lax.cond) |
| polar-express-per-iteration-coefficients | convergence-control | Registry of Newton-Schulz coefficient sets (quintic |
| precision-aware-tolerance | convergence-control | Tolerance and stagnation checks accounting for the residual floor of float32 iterates |
| rank-revealing-pivot-threshold | convergence-control | Strict pivoted-QR numerical rank at 1e-6×max pivot |
| relaxed-fixed-point-retry | convergence-control | Relaxed fixed-point iteration (0.03), retry with half the relaxation on non-convergence |
| residual-check-after-bracket-solve | convergence-control | Recheck convergence by physical residual (mass-flow relative error), not root-finder xtol |
| resolution-escalation-retry | convergence-control | On solver convergence failure retry with panel count 100→150→200 |
| secant-steffensen-fixed-point-acceleration | convergence-control | Secant/Steffensen acceleration of MultiApp Picard fixed-point iteration from the two previous iterates, then relaxation |
| sequential-domain-reduction | convergence-control | Sequential domain reduction (SDR) of the search range on detecting oscillation or drift |
| sliding-window-termination | convergence-control | Robust termination observing changes in x, f, and constraint violation over a period |
| time-budget-propagation | convergence-control | Pass the remaining time budget to inner solvers |
| two-tier-event-dt | convergence-control | Switch to a fine timestep (dt_fine) only near critical events |
| unbias-refit | convergence-control | After fixing the support set, remove coefficient bias with unregularized least squares |
| under-relaxed-outer-iteration | convergence-control | Blend outer iteration (target output → mass flow) updates with a relaxation factor |
| variable-scale-log-transform | convergence-control | Variable scaling + log transform of positive variables |
| wallclock-budget-schedule | convergence-control | Grow step size to fit the remaining time budget |
| access-conflict-parallel-scheduler | cpu-parallel | Run non-conflicting systems in parallel automatically via bitsets of per-system component access conflicts |
| async-distributed-evaluation | cpu-parallel | Distributed evaluation backends (multiprocessing/joblib/dask/ray), async ones processed as they finish |
| async-multirate-worker-queue | cpu-parallel | Decouple heavy low-rate submodels (engine deck 10 Hz) and I/O (60 Hz visualization, disk logging) into separate processes/threads with maxsize=1 latest-value queues |
| async-parallel-trial-workers | cpu-parallel | n_jobs parallel trials + JournalFileBackend storage so processes share one study, max_total_trials cap |
| barrier-parallel-postupdate | cpu-parallel | Resident thread per PostUpdate system + start/end barriers |
| batch-fitness-evaluator | cpu-parallel | Batch fitness evaluator (bfe) decoupled from the algorithm: decision vector batches sent to a process pool at once |
| block-thread-split | cpu-parallel | Split panels into blocks, one std::thread per block, partial sums after join |
| cacheline-aligned-work-slots | cpu-parallel | Split work into contiguous per-worker ranges (L2-friendly), 64-byte-aligned slots to remove false sharing, steal others' ranges in ring order when done |
| chunked-static-schedule | cpu-parallel | Compute static chunk size from work, thread count, and max chunk; parallel copy and set use static chunks of 2048 |
| cooperative-time-slicing | cpu-parallel | Yield to the event loop every 10 ms in the hot loop |
| future-pool-throttled-montecarlo | cpu-parallel | Launch Monte Carlo samples as a std::async future list capped at num_threads, collecting only finished ones |
| hot-loop-batch-class | cpu-parallel | FnBatch class that hands the item array to Rust once and keeps it; run/rank execute on all cores via rayon par_iter |
| island-model-parallel-evolution | cpu-parallel | Asynchronous island model: independent evolution per island, migration along a topology (parallelism and diversity together) |
| lockfree-action-state-queues | cpu-parallel | Atomic-pointer ring buffer + lightweight semaphore action queue, state buffer with atomic slot offsets |
| low-overhead-thread-pool | cpu-parallel | Lightweight threads bypassing the task scheduler (Polyester @batch) + serial with one thread |
| map-replica-workspace-partition | cpu-parallel | Function.map(n, openmp/thread): partition arg/res/iw/w by i*sz per replica i, check out memory objects ahead for lock-free parallelism |
| mpi-dynamic-task-farm | cpu-parallel | MPI master sends the next load case to workers signaling ready (ready/start/done/exit tags), results as per-case HDF5 |
| mpi-multistart-best-of | cpu-parallel | Multistart from random initial samples per MPI rank, then gather the best |
| mpi-round-robin-population-eval | cpu-parallel | Assign individual i to rank = i % size for evaluation, sync generations with gather/bcast |
| mpi-scatter-model-eval | cpu-parallel | MPI scatter/allgather for model evaluation only |
| multi-instance-isolated-sims | cpu-parallel | Parallel sims isolated by INSTANCE number in Docker network, subnet, and container names |
| native-kernel-ctypes-offload | cpu-parallel | Hot loops (UVLM, beam solver) in C++/Fortran shared libraries, Python only assembles via ctypes |
| nogil-dynamic-part-scheduling | cpu-parallel | Thread pool runs nogil compiled kernels pulling the next chunk via a shared counter (about 4 chunks per thread, at least 8 blocks), bit-identical results |
| numa-first-touch | cpu-parallel | In CPU multithreading, the thread that will use an array initializes it first (first-touch) |
| numa-interleave-bandwidth | cpu-parallel | Threads that use the data initialize it in parallel (first touch) to place it in NUMA-local memory |
| numa-irq-pinning | cpu-parallel | Pin communication processes to the NUMA node attached to the NIC, NIC interrupts on the same node |
| offthread-native-call | cpu-parallel | Release the GIL during Rust calls (py.detach) + Python ThreadPoolExecutor (num_threads=8) batch encoding |
| omp-schedule-hybrid-cores | cpu-parallel | OMP_SCHEDULE=dynamic on mixed P/E cores, static/auto on homogeneous cores (AMD) |
| openmp-dynamic-schedule | cpu-parallel | OpenMP schedule(dynamic) + per-thread temp lists since interaction list lengths vary per loop |
| openmp-matrix-free-stencil | cpu-parallel | C++ finite-volume A·x (interior + boundary residual) |
| openmp-stage-parallel | cpu-parallel | Parallelize per-stage horizon linearization and memory linking with omp for nowait, restore thread count after |
| optional-ray-remote-decorator | cpu-parallel | Parallelization decorator using ray remote functions when available, falling back to direct calls |
| parallel-chunked-pread | cpu-parallel | Split large I/O into 4MiB jobs for parallel pread/pwrite on a thread pool, bypass the pool below 1MiB |
| parallel-input-sets-bit-identical | cpu-parallel | Solve many input parameter sets in parallel on a rayon pool, bit-identical to the serial loop |
| parallel-mode-availability-check | cpu-parallel | Auto-detect from the environment whether multiprocess execution is possible and beneficial, off by default |
| parallel-population-evaluation | cpu-parallel | Parallel individual evaluation with ga/gamultiobj UseParallel + parpool(128) |
| parallel-tree-predict | cpu-parallel | Per-tree random forest prediction thread-parallel (sharedmem) |
| parallelism-mode-switch | cpu-parallel | Choose serial / multithreading / multiprocessing / cluster (slurm, etc.), determinism only in serial |
| per-node-parallel-derivatives | cpu-parallel | Thread-parallel (parallelFor) dynamics, cost, and derivatives per horizon node, cost sum via omp simd reduction |
| per-thread-duplicate-accumulator | cpu-parallel | Write per-point counter arrays instead of a shared counter in the parallel loop, sum serially afterward (no contention or atomics) |
| pluggable-parallel-eval-backend | cpu-parallel | Swap function-evaluation parallel backends (joblib, futures, mpire) via a protocol |
| problem-size-resource-request | cpu-parallel | Auto-request compute node count as current mesh vertex count / vertices per core |
| process-pool-episode-parallel | cpu-parallel | Distribute the scenario list to workers via multiprocessing Pool.imap, nominal run via pool.apply, pool auto-closed at the end |
| seeded-independent-run-pool | cpu-parallel | One core per input case via MPI |
| shard-data-generation | cpu-parallel | Split flight data generation into array jobs with --shard i --n-shards N |
| single-writer-snapshot-threads | cpu-parallel | One owning thread per datum; other threads read only immutable snapshots and send commands via queues |
| spawn-only-process-pool | cpu-parallel | Force the spawn start method on all platforms + ignore SIGINT during pool creation + global shared pool |
| stateless-tile-ukernel-api | cpu-parallel | Stateless microkernels process only some output tiles (m_idx, n_idx); thread distribution and scheduling left to the calling runtime |
| static-rank-partition | cpu-parallel | Evenly partitioned indices per rank (load_balance_inds) |
| subprocess-eval-pool-timeout | cpu-parallel | Run N evaluations concurrently as separate processes with machinefile core distribution; kill on timeout and keep the folder |
| task-graph-executor | cpu-parallel | Order CPU parallel work and GPU kernels with a Taskflow task graph (for_each_index, condition nodes) |
| task-parallel-offline-stage | cpu-parallel | Task-parallel reduction and interpolation offline stages with PyCOMPSs @task |
| thread-affinity-pinning | cpu-parallel | Read CPU topology (cache-sharing groups), place workers in groups, and split work among cache-sharing neighbors via constructive_sharing_mask |
| thread-count-invariant-parallelism | cpu-parallel | Fixed operation order gives bit-identical parallel decomposition regardless of thread count |
| thread-count-sweep-for-packing | cpu-parallel | For small models sweep 1-32 threads measuring step time to pick the CPU count that packs several runs per node |
| thread-safety-level-declaration | cpu-parallel | Problems and algorithms declare thread-safety levels; Python objects are none → process islands chosen instead of thread islands |
| threadpool-parallel-rollouts | cpu-parallel | Submit sampled-policy rollouts as thread pool jobs, reusing mjData per WorkerId |
| unified-par-layer | cpu-parallel | Put rayon parallel and sequential fallback (no wasm threads) behind two helpers for one code path, passing only elementwise ops so results match |
| work-stealing-coprime-walk | cpu-parallel | Per-worker run queues; idle workers steal from other queues via random walks with coprime strides (owner PopFront single-thread optimized) |
| worker-initializer-state-ship | cpu-parallel | Process pool worker initializer deserializes the heavy linter object once with dill into a global; work units (files) send only paths |
| worker-pool-scatter | cpu-parallel | Push the model and scatter the training set to a worker pool, then evaluate in parallel |
| async-retry-exponential-backoff | data-pipeline | Retry only retryable errors with exponential backoff |
| batched-paged-ingestion | data-pipeline | Batch ingestion per page token + in-batch dedup, then bulk write |
| bfd-sequence-packing | data-pipeline | Multipack: concatenate sequences into one row and pass boundaries to FA via cu_seqlens (4D mask without FA) |
| binary-format-io | data-pipeline | Write fields as binary (tobytes), optional compression |
| block-shuffle-cache-limit | data-pipeline | Block shuffle scattering shard samples only within block_size, limiting shards needed at once (cache lower bound) |
| bounded-prefetch-pump | data-pipeline | Dedicated dispatcher thread preloads at most N samples with semaphore (depth) backpressure, delivers FIFO, propagates exceptions through the queue |
| changed-only-sync | data-pipeline | Apply only links the physics engine reports as changed to the ECM (full comparison otherwise) |
| checkpoint-restart-optimizer | data-pipeline | Pickle evaluation results every batch → restart from previous results |
| checkpointable-loader-state | data-pipeline | Iterators have get_state/set_state and pass state to worker processes for deterministic resume |
| chunk-and-slab-io | data-pipeline | Split large tensors into 512MB chunks for parallel I/O (concurrency 16 per rank), group small tensors into 128MB slabs to cut I/O count |
| chunked-resumable-archive | data-pipeline | Store bulk rollout results compressed per chunk, checksum manifest for resume and recovery |
| content-hash-build-cache | data-pipeline | Cache build artifacts (.tar.zst+meta) per Turbo task hash (16 hex digits), ported and restored in CI |
| control-data-plane-split | data-pipeline | Master only decides object placement (replica descriptors); bytes move directly between clients' registered buffers, no central server on the data path |
| craq-read-any-replication | data-pipeline | Chain replication (CRAQ): writes head to tail, reads spread over all replicas, scaling read bandwidth with replica count |
| dependency-versioned-result-cache | data-pipeline | Monotonic versions per parameter group (Watched) and declarative dependencies (@mode) + value-hash disk cache skip re-analysis on unrelated changes |
| deterministic-shuffle-permutation | data-pipeline | Compute index→sample with a pseudorandom permutation (_prp, Feistel-like) for deterministic, instantly resumable random access without a shuffle buffer |
| direct-io-gds-chunking | data-pipeline | Tune GDS (GPUDirect Storage) read chunks of 2MB and O_DIRECT 4KB alignment to powers of two |
| eager-npz-weight-preload | data-pipeline | Preload all surrogate weights (.npz) and distribution stats into memory at module import to remove inference latency |
| elastic-deterministic-shuffle | data-pipeline | Deterministic global order based on canonical nodes: same sample order and resume when actual node/GPU counts change |
| expiring-token-cache | data-pipeline | Token cache keyed on expiry time (with margin for needed time) |
| failed-run-artifact-cleanup | data-pipeline | Delete large field files of failed runs, keep only logs and convergence history |
| fast-sandbox-crun-tmpfs | data-pipeline | Start code-reward sandboxes in 0.04s with crun, precreated cgroups, and tmpfs overlays |
| fingerprint-metrics-cache | data-pipeline | Disk cache and invalidation of benchmark metrics via SHA-256 fingerprints of normalized config and paths |
| freshest-state-first | data-pipeline | When the link backs up, send only the newest copy of state messages and drop stale ones (+mavlinkX compression, RADIO_STATUS flow control) |
| gpu-entropy-coding-compression | data-pipeline | Convert KV to quantized symbols and GPU arithmetic-code with per-(layer, channel) CDFs to cut storage and transfer (CacheGen) |
| gpu-segment-tree-per | data-pipeline | Prioritized replay sum/min segment trees in CUDA: thread per query for queries and lower-bound search, per-level kernels for updates |
| hash-delta-sync | data-pipeline | Compute deltas of only additions, deletions, and moves by comparing path+hash lists |
| hostmem-ckpt-then-hdfs-broadcast-restore | data-pipeline | Dump checkpoints to host memory in seconds, then async to HDFS; on recovery one worker per DP group reads and broadcasts |
| in-memory-replica-recovery | data-pipeline | Joining or recovering groups receive state directly from live peers via HTTP/ProcessGroup instead of disk checkpoints (separate recovery stream) |
| in-memory-restart-and-breakpoint-persist | data-pipeline | On training process failure the agent emergency-persists shared-memory checkpoints; restarted processes load from memory instead of disk |
| incremental-remote-cache | data-pipeline | RDB storage wrapper caches by incrementally querying only ids after the last completed id + the set of unfinished ids |
| lazy-columnar-query | data-pipeline | Stack filters and column selection as a LazyFrame plan, collect once on demand |
| length-bucketed-batching | data-pipeline | Sort by length only within buckets a few times the batch size to reduce padding |
| load-time-resharding | data-pipeline | Save with parallelism-agnostic tensor shard metadata, auto-reshard to the new parallel config at load |
| logical-physical-batch-dispatch | data-pipeline | Separate per-host logical input feeds from the global physical batch (InputDispatcher): only some hosts read data, others pad, shapes converted |
| lookahead-batch-nonblocking-h2d | data-pipeline | DataLoaderShard calls next() one batch ahead and sends the current batch to GPU non_blocking, overlapping H2D with reading the next batch |
| low-discrepancy-collocation | data-pipeline | Collocation with Hammersley, Sobol, Halton, LHS low-discrepancy samples |
| lowrate-index-hires-cache | data-pipeline | Store 10 Hz tracks as the base timeline, re-parse full resolution on demand into a disposable per-flight cache DB |
| manifest-sampling-without-replacement | data-pipeline | Sample shards without replacement from a manifest for exact token progress per checkpoint |
| memoize-static-data-load | data-pipeline | Memoize parsing of static package data |
| minibatch-fitness-full-hof | data-pipeline | Compare population on minibatches, rank the hall of fame (HoF) on full data |
| multi-disk-mirror-read | data-pipeline | Parallel reads from a second NVMe copy |
| neat-packing-segment-ids | data-pipeline | Put sample numbers (1,2,3..) in packed rows' attention_mask and convert to cu_seqlens to block cross-sample attention |
| numpy-inference-no-framework | data-pipeline | Train in PyTorch, infer with npz weights + pure NumPy (no dependency) |
| ocdbt-aggregated-checkpoint-files | data-pipeline | Group batched writes into one version: large data files + B+tree index instead of thousands of small objects |
| offline-artifact-disk-cache | data-pipeline | Disk-cache surrogate training data with pickle |
| opportunistic-direct-io | data-pipeline | Read only the page-aligned middle of a file range with O_DIRECT, unaligned ends via buffered I/O, through an aligned bounce buffer if the buffer is unaligned |
| page-aware-quasi-random-order | data-pipeline | Quasi-random order sampling within a few buffered data file pages (removes random-access I/O) |
| persistent-disk-result-cache | data-pipeline | Accumulate tuning results (task hash → best schedule trace) in a JSON DB, reused on recompilation |
| persistent-shared-eval-store | data-pipeline | SQLite (WAL) persistent cache shared across processes and resumable after restart, Manager DictProxy sharing |
| pinned-host-staging | data-pipeline | DataLoader num_workers>0 + pin_memory=True to overlap input prep and transfer with training |
| pinned-ring-async-h2d | data-pipeline | Ring of 16 page-locked host slots + per-slot events for truly async DMA batch H2D |
| preallocated-decimated-logging | data-pipeline | Preallocate log buffers before simulation and record at decimated intervals |
| rank0-dispatch-broadcast-batch | data-pipeline | DataLoaderDispatcher: only rank0 reads the dataset, concatenates num_processes batches, broadcasts the structure with broadcast_object_list… |
| rendezvous-zero-copy | data-pipeline | Above the eager threshold, RTS/RTR handshake then remote GET/PUT zero-copy; direct pointer copy in the same address space |
| replicated-tensor-dedup-save | data-pipeline | Assign tensors replicated on all ranks (DDP params, etc.) to the single rank with the lowest write load for distributed saving |
| restart-from-population-folder | data-pipeline | Record a folder and CSV per evaluation, resume from the best individual in the restart file |
| resumable-append-log | data-pipeline | Write Monte Carlo I/O as a row log and resume from the interruption point by reading completed indices |
| sharded-interleaved-input-pipeline | data-pipeline | Split file shards per process (interleave, parallel map, parallel batch, AUTOTUNE) with the batch axis as [devices, per device] |
| sharded-sequential-io | data-pipeline | Pack many small files into large tar shards for sequential-only reads, distribute shards to nodes and workers via islice |
| shared-memory-index-passing | data-pipeline | Preallocate trajectory tensors in shared memory and pass only buffer indices (slices) between processes |
| shared-weights-version-poll | data-pipeline | Poll only the shared-memory policy version number and copy weights only when it changes |
| shm-checkpoint-async-persist | data-pipeline | Byte-copy GPU state into a contiguous shared-memory buffer without pickling; a separate launcher (agent) process persists asynchronously |
| size-balanced-write-buckets | data-pipeline | Balance tensor write items across writer threads and files by greedy descending size (LPT) |
| sliding-window-dataset | data-pipeline | Pre-unfold time series into (batch, seq, window, dim) windows without crossing recording boundaries |
| sqlite-wal-incremental-vacuum | data-pipeline | SQLite WAL + synchronous NORMAL + background incremental_vacuum in small chunks |
| step-checkpoint-restart | data-pipeline | Save resume.pt (weights, optimizer, step position, RNG) every N minutes; resume from the same point after interruption |
| streaming-shuffle-buffer | data-pipeline | Shard-order shuffle + streaming shuffle drawing randomly from a fixed-size buffer (fill only initial at start, emit immediately) |
| streaming-trace-parse | data-pipeline | Read large JSON traces with a C-backend streaming parser (ijson yajl2_c) and per-rank multiprocessing |
| usrbio-shared-ring-zero-copy-io | data-pipeline | FUSE path handles only metadata ops; data goes through user-daemon shared-memory Iov |
| versioned-shared-job-cache | data-pipeline | Share identical in-flight requests + bounded LRU cache versioned by input metadata + concurrency cap |
| zero-copy-framework-interop | data-pipeline | Wrap raw buffers as Arrow arrays zero-copy (Array.from_buffers); sort engine swappable among polars/arrow/duckdb |
| zmq-ipc-req-rep-bridge | data-pipeline | Container-Python ZMQ REQ/REP over IPC sockets with deferred-reply correlation |
| allocation-count-diagnostics | diagnose | Wrap the assembly loop in @allocations to measure and warn on allocation count each run (excluding sparsity-pattern growth and parallel fixed cost) |
| async-activity-buffer-tracing | diagnose | Receive CUPTI activity records in fixed-size async buffers to minimize instrumentation overhead |
| cache-upper-bound-headspace | diagnose | Cache batches in memory to measure the zero-loading-cost training speed (upper bound) first and judge optimization headroom |
| collective-flight-recorder | diagnose | NCCL flight recorder (collective ring-buffer log) + online config-change tracking + slow-rank detection to find hang causes fast |
| comm-comp-overlap-ratio | diagnose | Compute fraction of communication-kernel time overlapped with compute via a cumulative-state sweep |
| complexity-fit-bigo | diagnose | Least-squares fit results across input sizes to O(1)/O(N)/O(NlogN)/O(N^2)/O(N^3) and report RMS |
| copy-volume-sampling | diagnose | Sample memcpy bytes to expose hidden data copies as per-line copy volume (MB/s) |
| cpu-gpu-correlation-linking | diagnose | Link CPU launches and GPU execution via correlation id and external correlation to attribute GPU time per operator |
| cpu-headroom-noisy-neighbour | diagnose | Keep data-loading CPU utilization under 40%; a busy CPU delays GPU kernel launches and slows training |
| device-choice-benchmark | diagnose | Measure step time on 8 CPU cores vs GPU (A40/A5000) and extrapolate full-run time to choose the device |
| dry-run-workload-dump | diagnose | dry_run dumps only workload (occupied cells, ray count) for algorithm A/B |
| ecm-performance-model | diagnose | ECM model: predict cycles per cache line as max(T_OL, Σ T_nOL); compute saturating core count from memory-bus utilization |
| folded-stack-aggregation | diagnose | Fold sample stacks into one line 'a;b;c count' as a common format across tools |
| framework-overhead-pct | diagnose | At the same env count, measure pure physics-step SPS (decimation-normalized) and env.step SPS, each wrapped in sync; overhead% = 100(1 |
| gil-idle-aware-sampling | diagnose | Read OS thread state and the GIL-holding thread together to separate idle and GIL-wait samples |
| gpu-clock-boost | diagnose | nvidia-smi boost-slider --vboost 1 lowers memory clock and raises core clock (for compute-bound LLMs) |
| gpu-idle-time-taxonomy | diagnose | Classify GPU idle time into host wait, inter-kernel gaps, and other |
| hw-counter-derived-metrics | diagnose | Compute FLOP/s, DRAM bandwidth, arithmetic intensity, and vectorization ratio from hardware counter event groups and formulas |
| inject-solver-runtime-stats | diagnose | Regex-patch generated code to insert solver runtime/state statistics structs and early return on QP failure |
| isolated-pipeline-benchmark | diagnose | Measure target step time on synthetic data and time standalone_dataloader alone to decide whether data is the bottleneck |
| kernel-sequence-mining | diagnose | Find frequently repeated kernel sequences and mark them as fusion candidates |
| kv-cache-memory-estimate | diagnose | Estimate weights/KV (bytes per token × context)/compute buffers from GGUF header and command line |
| latency-split-queue-device | diagnose | Record latency split into total latency, device execution time, and queue wait, with mean, stddev, and count |
| launch-delay-stats | diagnose | Pair CPU launch APIs and GPU kernels by correlation id for launch latency and short-kernel statistics |
| loop-carried-dependency-analysis | diagnose | Classify latency-bound loops by the longest path of the register/memory dependency DAG and loop-carried dependency cycle latency |
| marker-region-counters | diagnose | Measure counters only in regions of interest via code markers (LIKWID_MARKER_START/STOP) |
| null-injection-zero-cost-annotation | diagnose | Instrumentation function pointers are NULL when no tool is injected: annotation cost is one branch, init is one atomic call |
| on-demand-trace-trigger | diagnose | Trigger tracing remotely on running jobs via config file or daemon |
| out-of-process-sampling | diagnose | Sample stacks by reading target process memory externally (no instrumentation) |
| pairwise-regroup-straggler-precheck | diagnose | Before training, pair nodes and run DDP jobs; re-pair slow nodes with fast ones and flag nodes slow both times as stragglers |
| per-chip-batch-comm-roofline | diagnose | Communication-bound criterion: bf16 matmul is compute-bound only when token batch > 240 |
| per-process-vram-attribution | diagnose | Attribute VRAM and GPU activity per process (OS counters, NVML, DRM fd scan) |
| per-step-exec-time-logging | diagnose | Measure and log RK4 + control algorithm runtime (µs) every control cycle |
| perf-event-counter-groups | diagnose | Group perf_event_open counters under per-PMU/CPU group leaders, read at once, normalize by iteration count |
| portability-blockers | diagnose | Tag each hotspot with porting blockers (I/O, RNG, global state, entry-script location) and propagate helper blockers to callers |
| preflight-memory-budget | diagnose | 16 bytes per parameter (bf16 2 + grad 2 + fp32 master 4 + Adam 8 |
| queue-stats-bottleneck-locate | diagnose | Find the bottleneck stage from inter-stage queue occupancy/wait stats (full queue: downstream bottleneck; empty: upstream) |
| registered-string-handles | diagnose | Register repeated range names once and reuse handles (no per-call string copy); separate libraries by domain |
| roofline-analysis | diagnose | Kernel time = first read (DRAM) + re-reads (L2 2.5x, L1 8x by cache size) + writes, assuming 95% overlap with compute + 1µs launch |
| signal-deferral-python-native-split | diagnose | Separate per-line Python vs native time using the fact that timer signals are deferred during native calls |
| smallest-layer-first-porting | diagnose | Port to GPU from the least invasive layer: accelerated mode, then native libraries, then hand kernels; optimize GPU-native framework code within that |
| static-port-pressure-throughput | diagnose | Predict per-iteration minimum cycles (throughput bound) by optimally distributing load over candidate execution ports per instruction |
| straggler-rank-detection | diagnose | Per-rank section-time heatmap with CUDA event timers; remove slow hosts (0.5%) and software stragglers such as GC |
| threading-layer-check | diagnose | UserWarning when Numba falls back to the slow workqueue threading layer (no TBB/OpenMP detected); log config at debug |
| threshold-allocation-sampling | diagnose | Low-cost memory profiling that records samples only when net alloc-free change exceeds a threshold (1MB) |
| tight-feedback-loop-first | diagnose | Before fixing, first build one fast, deterministic command that catches the failure |
| topdown-microarch-analysis | diagnose | Top-down decomposition of pipeline slots into Frontend, Bad Speculation, Backend (Memory/Core), Retiring; drill down the bottleneck branch |
| trace-critical-path-attribution | diagnose | Build a CPU op/launch/kernel dependency graph from traces and classify the bottleneck via the critical path |
| ad-constraint-jacobians | differentiation | Auto-generate multibody constraint Jacobians with JAX jacfwd/jacrev |
| ad-response-sensitivity | differentiation | Differentiate the full response with JAX AD, validated against finite differences |
| adjoint-gradient | differentiation | Shape/operating-variable gradients via discrete adjoint, checked against complex-step |
| analytic-jacobian-for-stiff-solver | differentiation | Automatically pass analytic Jacobians from motors/loads to implicit (LSODA/Radau/BDF) solvers |
| analytical-rbd-derivatives | differentiation | Analytic derivatives of dynamics algorithms (RNEA/ABA/contact dynamics derivatives, second order) |
| autodiff-objective-gradient | differentiation | Differentiate estimator variance with torch autograd to supply jac to SLSQP |
| bitvector-sparsity-propagation | differentiation | Propagate dependency (sparsity) with 64 directions packed in one 64-bit integer; refine large problems from coarse blocks |
| branch-free-ad-environment | differentiation | Branch-free scalar-template atmosphere/gravity/frame-transform models to minimize AD/EKF tape re-recording |
| cached-sparse-total-jacobian | differentiation | Cache sparse Jacobians (JT) per point set, invalidate only on design-variable change; backprop multiple objectives in one matmul |
| complex-step-derivative | differentiation | Compute constitutive tensors (material tangent) via complex-step |
| const-jacobian-entry-folding | differentiation | Fold Jacobian entries proven independent of (t, y, ẏ, inputs) into compile-time constants, skipped at each evaluation |
| constant-linear-jacobian-declare | differentiation | For components linear in inputs, declare Jacobian (XᵀX)⁻¹Xᵀ once as constant val at setup; skip compute_partials |
| derivative-skip-interpolation | differentiation | Compute finite-difference dynamics derivatives only at skip-interval points (parallel), linear interpolation in between |
| differentiable-energy-to-force | differentiation | Write only the energy function; forces generated automatically by jax.grad |
| dual-backend-autograd | differentiation | NumPy/PyTorch dual backend (Backend protocol) preserving autograd in the same code |
| dual-shadow-linearize | differentiation | Cache ForwardDiff dual-number shadow objects for Jacobians (linearization) |
| fd-linearization-state-space | differentiation | Build linear A/B/C/D matrices from forward-difference (epsilon 0.01) Jacobians at the trim point |
| forward-mode-dual-ad | differentiation | ForwardDiff dual-number gradients (few parameters) + finite-difference fallback |
| forward-mode-jacobian-few-params | differentiation | Exact Jacobians via jacfwd (forward mode) for residuals with few parameters and many outputs |
| forward-reverse-mode-selection | differentiation | Assemble narrow rows with forward tangents and wide Jacobian rows with reverse mode (adjoint, SSA tape) |
| fused-energy-gradient-single-pass | differentiation | Energy and gradient together from squared distance (no sqrt) |
| gauss-newton-forward-exact-adjoint | differentiation | Gauss-Newton tangent for forward Newton, exact tangent for adjoint |
| gpu-kernel-ad-enzyme | differentiation | Reverse-mode differentiate GPU kernels themselves with Enzyme autodiff_deferred (kernel-level AD) |
| graph-adjoint-linear-solve | differentiation | Global K U = F as a solve_linear graph node; design-variable gradients via reverse mode (adjoint) |
| hvp-forward-cache | differentiation | make_hvp: reuse one forward trace for multiple Hessian-vector products at the same point |
| implicit-adjoint-component | differentiation | Linear system as an implicit component differentiated via adjoint |
| implicit-diff-reuse-factorization | differentiation | Solve AutoDiff inputs in double, gradients via implicit function theorem reusing the Hessian factorization |
| implicit-fixed-point-vjp | differentiation | Register fixed-point iteration as a primitive; backward is an adjoint fixed-point iteration (no unrolled storage) |
| implicit-function-ad | differentiation | Compute solution derivatives of root-finding via implicit function theorem (ImplicitAD.implicit) instead of tracing iterations with AD |
| jacobian-coloring | differentiation | Sparse Jacobians in chromatic-number (O(χ)) passes via graph coloring (SparseMatrixColorings) and DifferentiationInterface |
| jacobian-free-adjoint-vjp | differentiation | Compute [dR/dW]^T·v matrix-free with a reverse-mode AD tape (MatShell) |
| jax-jvp-vjp-in-mdo-component | differentiation | Provide matrix-free partials for OpenMDAO components via JAX jvp/vjp (compute_jacvec_product) |
| lazy-cached-jacobian | differentiation | Compute only the needed J[i,j] and reuse per (output, input) pair |
| local-ad-sparse-assembly | differentiation | Differentiate local node/edge physics with forward AD (small Dual) and assemble additively into the global sparse Jacobian |
| odeint-adjoint-augmented | differentiation | odeint as a primitive; gradients by integrating the augmented state [y, vjp_y, vjp_t, vjp_args] backward |
| parallel-fd-gradient | differentiation | Split finite-difference/complex-step gradients across MPI round-robin over design variables |
| parametric-ad-tape-reuse | differentiation | Cache implicit RK stage AD tapes across steps via CppAD dynamic parameters (new_dynamic); auto re-record on branch change |
| relevance-pruning | differentiation | Skip systems/variables unreachable from the current derivative seed (design var -> response) in linear solves via graph reachability; cache results |
| shared-kernels-capture-and-ad | differentiation | Same Warp kernels shared by the CUDA Graph path and reverse-mode AD (BPTT) path, buffers passed as arguments |
| single-sweep-vector-forward-jacobian | differentiation | Dense Jacobian in one tape pass via CppAD multi-direction single sweep Forward(1, n, I) instead of n repeats |
| smooth-log-concentration-gating | differentiation | Replace hard cutoffs of trace species with overflow-free sigmoid gates and analytic log-limit derivatives for differentiable equilibrium |
| sobolev-jvp-loss | differentiation | Sobolev loss fitting output sensitivity (derivative) data via random-direction JVPs |
| solution-sensitivity-reuse | differentiation | Reuse the converged Jacobian to get analytic dN/dT, dN/dp sensitivities at no extra cost |
| sparse-ad-mode-selection | differentiation | Sparse autodiff + automatic forward/reverse mode selection |
| sweeping-gradient-adjoint | differentiation | Sweeping gradient method for ODEs with events (backward adjoint via interpolation of the forward solution) |
| tangent-sensitivity-defect-correction | differentiation | Parameter derivatives of the converged solution in tangent mode: one linear solve per parameter, defect correction using the solver's own Newton linearization as approximate inverse |
| type-generic-ad-friendly-rhs | differentiation | Make integrator scratch and model executor generic over scalar type T for exact Jacobians/linearization via ForwardDiff.Dual |
| zero-coordinate-shift-ad | differentiation | ZCS: differentiate w.r.t. one scalar shift z instead of per coordinate to cut DeepONet derivative cost |
| act-halting-early-exit | divergence | Halt iteration per position by ACT cumulative halting probability; exit the loop when all halt |
| active-list-compaction | divergence | Compact active particles into a contiguous list via prefix sum of active flags; later kernels launch only for the active count |
| batch-with-per-slice-fallback | divergence | Bulk operation first; on failure retry per chunk and mark only the impossible chunks |
| carryless-prefix-xor | divergence | clmul of the quote mask (carryless multiply by all ones) = prefix-xor marks in-string bits in one instruction; cross-block state via arithmetic shift |
| conditional-softmax-rescale | divergence | FA4: skip O rescaling when the row max rises less than a threshold (log2 units) (rescale_threshold) |
| early-exit-unconverged | divergence | During optimization, abort remaining analyses if any operating point fails to converge |
| encoded-task-switch | divergence | Encode task rules as integer arrays and scan a lax.switch decoder; per-env rules vmap as one program |
| event-aligned-step-clamp | divergence | Align step end with the next event time |
| event-overshoot-dense-interp | divergence | Evaluate event/sensor sample times by dense_output interpolation after the adaptive step passes, instead of forcing time nodes |
| event-root-spline-localization | divergence | Find event-function zeros with brentq on a spline built from recent step points |
| fixed-iteration-scan-solver | divergence | Iterative solvers (Jacobi, multigrid V-cycle, smoother) as fixed-count lax.scan, skipped via cond once converged |
| fixed-timestep-accumulator | divergence | Fixed-dt accumulator loop decoupled from render frames |
| host-precompute-stage-inputs | divergence | Pre-interpolate RK4 stage times and control inputs on the host and pass as arrays (removes data-dependent branches inside jit) |
| inbounds-after-explicit-check | divergence | Check axes once outside the loop and propagate @inbounds (never disable bounds checks globally) |
| mask-only-boundary-tiles | divergence | Apply causal mask only to diagonal blocks (separate STAGE); off-diagonal blocks take the maskless fast path |
| multirate-model-scheduling | divergence | Run each model/FCS channel only every N frames by its rate (rate, execrate) |
| pad-dynamic-slice-view | divergence | Select per-agent-direction start index via switch and crop the view with dynamic_slice; visibility via scan mask |
| skip-eval-zero-prior | divergence | Skip model evaluation for candidates with zero prior |
| smooth-piecewise-blend | divergence | Join piecewise-model (atmospheric layer) boundaries with cubic polynomials for smoothness; masks remove branches |
| static-entity-skip | divergence | Keep a set of static models and sub-links excluded from updates |
| static-shape-action-mask | divergence | Represent variable-length combinatorial problems as max-size fixed arrays + boolean action masks (.at[].set updates) |
| two-arity-zoh-walk | divergence | Separate compiled work for continuous internal stages (0-arg) and discrete boundaries (tick arg) to remove hot-path branches |
| uniform-fastpath-vector-check | divergence | Range reduction via 3-term Cody-Waite first, then |
| verlet-skin-lazy-rebuild | divergence | Build neighbor lists with cutoff + skin (dr_threshold); rebuild via lax.cond only when max displacement exceeds skin/2 |
| warp-coalesced-requests | divergence | When the whole warp targets the same destination, confirm with __match_all_sync and let one leader issue the request |
| async-partial-batch-recv | env-vectorization | Return only the first batch_size of num_envs to finish (async batching) |
| async-subprocess-vecenv-shared-memory | env-vectorization | Subprocess vector env: observations written directly to shared memory; pipes carry only scalars (reward, cost, done) |
| batched-agent-calls | env-vectorization | Gather parallel env observations and call agent act/observe once (timestep-synchronous) |
| env-native-vectorization | env-vectorization | If the env is is_vectorizable, batch reset/step num_parallel in one object instead of remote processes |
| mpmd-multi-sim-vecenv | env-vectorization | Connect M external solvers to one policy via MPMD concurrent execution (step_async/step_wait) |
| torch-batched-linear-env | env-vectorization | Step N discretized linear state-space systems at once with torch batched matmul |
| vecenv-choice-dummy-default | env-vectorization | Default to DummyVecEnv (SubprocVecEnv mostly gives no gain and costs memory), selectable |
| vmap-domain-randomization | env-vectorization | Batch physics parameters (System) along the env axis and vmap via in_axes: per-env mass/friction in one kernel |
| array-api-backend-dispatch | gpu-residency | Run the same algorithm code on NumPy/PyTorch/CuPy (CUDA) via Array API (array_api_compat) namespace dispatch |
| buffer-requirements-zero-copy | gpu-residency | Query backend buffer requirements (size, alignment, buffer kind); register matching user buffers directly, CPU copy only otherwise |
| copy-compute-stream-overlap | gpu-residency | Input copy, compute, output copy on 3 separate streams + events with depth 2 so the next iteration's H2D overlaps current compute |
| double-buffer-group-activation-offload | gpu-residency | Per-layer-group activation CPU offload with two dedicated d2h and h2d streams |
| gpu-capability-type-gate | gpu-residency | Block active AD types from GPU kernels via a compile-time type trait (su2_gpu_capable_v), keeping the host path |
| gpu-residency-tracking | gpu-residency | Track residency of GPU tensor handles to avoid unnecessary gathers (device-to-host copies) |
| graph-capturable-optimizer | gpu-residency | Keep step, lr, inv_scale as device tensors read by pointer so the optimizer is CUDA Graph capturable (no host scalars) |
| input-memory-import-zero-copy | gpu-residency | Map then Import when input memory origin matches the backend import flags; create a copy workload only otherwise |
| reloadable-nccl-group | gpu-residency | On offload, destroy NCCL process groups and recreate on reload (wrapping dist.new_group) |
| sim-step-graph-review-checklist | gpu-residency | Sim step loop review checklist: whole-frame graph including collision, warm up before capture |
| switchable-array-backend | gpu-residency | Compatibility function layer switching numpy/torch backend, device, dtype via config |
| vmm-ldpreload-gpu-offload | gpu-residency | LD_PRELOAD replaces the caching allocator's cudaMalloc/cudaFree with CUDA VMM APIs to release and restore training-process GPU memory wholesale |
| zero-copy-sim-tensor-views | gpu-residency | Expose PhysX GPU buffers (cuda_rigid_body_data etc.) as torch tensor views for zero-copy read/write |
| adaptive-penalty-update | gradient-based | Adapt ADMM penalty rho via spectral (max/min eigenvalue)/OSQP/linear rules |
| analytic-gradient-for-scipy | gradient-based | Supply analytic gradients of the SSE objective to scipy minimize |
| batched-lbfgs-free-constants | gradient-based | Fit free constants of candidate expressions with a few torch L-BFGS steps at ultra-low tolerance |
| constant-opt-probability | gradient-based | Constant optimization (BFGS, 8 iters, 2 restarts) only with probability 0.14 instead of every iteration |
| gradient-guided-sampling | gradient-based | Apply constraint-energy gradients to the x0 prediction at each reverse diffusion step (conditioning without classifier retraining) |
| inplace-newton-fd-jacobian | gradient-based | In-place FD Jacobian + LAPACK getrf!/getrs! + backtracking Newton |
| lm-unconstrained-first-qp-fallback | gradient-based | LM step tries unconstrained Cholesky first, warm-started QP only on bound violations |
| multi-round-lbfgs-resample | gradient-based | Split the L-BFGS budget into rounds, resampling the batch and resetting history each round |
| multistart-acq-optimization | gradient-based | Large random sample, then multi-start L-BFGS-B from the top seeds |
| multistart-constant-fit | gradient-based | Constant optimization from the original value once plus several random restarts, keep the best score |
| nonmonotone-linesearch | gradient-based | Non-monotone Armijo line search against a moving average + filter line search |
| nystrom-pcg-newton | gradient-based | NNCG: Newton direction via CG preconditioned by a randomized Nyström Hessian approximation + Armijo line search |
| panoc-lbfgs-forward-backward | gradient-based | L-BFGS direction + line search on the forward-backward fixed-point residual over easily projected constraints (PANOC) |
| parallel-linesearch-rollouts | gradient-based | Evaluate iLQG line-search step candidates (log-spaced) simultaneously via parallel feedback rollouts and pick the best |
| pem-kalman-residual-sysid | gradient-based | PEM on Kalman prediction error (innovation) + instability penalty + ML reweighting |
| preconditioned-two-loop-center | gradient-based | Apply Hessian diagonal preconditioning only to the two-loop center (H0); otherwise gamma scaling |
| reduced-newton-gibbs-minimization | gradient-based | Solve Gibbs minimization by Newton reduced to element Lagrange multipliers (log variables, relaxation, symmetric linsolve) |
| relative-curvature-guard | gradient-based | Accept L-BFGS pairs by the relative criterion s·y > eps·/s/·/y/ (drop absolute and overly aggressive cautious criteria) |
| scaled-bounded-newton-linesearch | gradient-based | Trim Newton solver combining residual scaling, condition-number (rcond) checks, and bound-clamping backtracking line search |
| screen-then-polish-multistart | gradient-based | Sample broadly, screen by cheap objective values only, gradient-descend only the top few |
| self-scaled-quasi-newton | gradient-based | Self-scaling BFGS/Broyden (SSBFGS, SSBroyden) dense inverse Hessian + strong Wolfe |
| smooth-max-min-approximation | gradient-based | Replace max/min with smooth approximations for continuous gradients |
| smooth-penalty-mellowmax | gradient-based | Linear/quadratic penalties smoothly activating inequality constraints via mellowmax |
| split-residual-jacobian-newton | gradient-based | Separate residual and Jacobian evaluation (SplitResidualJacobian) to skip Jacobians on line-search rejection and convergence |
| variable-projection-lm | gradient-based | Exponential fitting via variable projection (VarPro) + Levenberg-Marquardt |
| constant-liar-batch | gradient-free | Treat RUNNING trials as bad values so parallel workers do not propose the same neighborhood (on by default) |
| fisher-information-experiment-design | gradient-free | Maximize Fisher information log det (D-optimal)/trace (A-optimal) via differential evolution to design the next test maneuver |
| global-then-local-optimization | gradient-free | Global (DIRECT-L) search then local (BOBYQA) refinement |
| inertia-schedule-profiles | gradient-free | PSO inertia-weight decay schedule (quick/exhaustive profiles) |
| interleaved-random-configs | gradient-free | Stochastically interleave random configurations between surrogate-model proposals |
| mirrored-sampling | gradient-free | Variance reduction via mirrored sampling (±z) |
| restart-increasing-population | gradient-free | IPOP/BIPOP restarts (population doubling) |
| speculative-parallel-eval-cancel | gradient-free | Speculative parallel evaluation of candidate points + cancel unneeded ones + value cache |
| spsa-single-perturbation-gradient | gradient-free | Estimate gradient from one random direction on the hypersphere regardless of dimension (2 evaluations) |
| tempered-smc-annealing | gradient-free | Introduce likelihood gradually with adaptive-tempering (phi 0 to 1) SMC |
| amortize-model-selection | hyperparameter-optimization | Disable model selection (cross-validation grid) or run it only every k generations |
| async-successive-halving-pruning | hyperparameter-optimization | Asynchronous successive halving (ASHA): on reaching a rung, promote if in top 1/η of competitors finished so far, else stop immediately (no sync wait) |
| batch-size-token-warmup | hyperparameter-optimization | Ramp batch size from 16M to 64M tokens over the first 500B tokens |
| bayesian-autotune-comm-params | hyperparameter-optimization | Bayesian optimization of fusion threshold (0-64MB) and cycle (1-100ms) scored by median throughput (bytes/s) |
| heartbeat-zombie-trial-recovery | hyperparameter-optimization | Per-trial heartbeat thread: mark lost trials FAIL to prevent retry/sampling bias |
| latency-gated-model-size-search | hyperparameter-optimization | Constrained MLP search, depth first then width; only sizes passing 1-CPU-thread p99<50 ms, max<100 ms are candidates, evaluated on held-out seeds |
| learning-curve-percentile-early-stopping | hyperparameter-optimization | Learning-curve percentile early stopping: after min_progression and min_curves, stop bottom p% trials at equal progress, with patience window and top protection |
| log-reparam-search-space | hyperparameter-optimization | Search γ and GAE λ log-uniform in 1-γ; n_steps and batch_size as power-of-two exponents |
| lora-lr-scaling-rule | hyperparameter-optimization | Optimal LoRA LR ≈ 10x full fine-tuning (fit 9.8); transfer across models via calibration-table ratios (transfer_lr) |
| median-stopping-pruner | hyperparameter-optimization | Stop when worse than the median of prior trials at the same step (Median/Percentile); Wilcoxon signed-rank pruner for averaging over problem instances |
| multi-fidelity-successive-halving | hyperparameter-optimization | Successive halving (SH) and Hyperband eliminate most configs at small budget |
| multi-round-increasing-step-tuning | hyperparameter-optimization | Under compute limits, round 1 explores widely with ~10%-length short runs; round 2 runs only a few good points at full length |
| mup-width-hparam-transfer | hyperparameter-optimization | μP: scale matrix lr by 1/width, output-layer input by 1/width, attention by 1/d via width_mult so small-model HPO transfers to large models |
| optuna-pruned-hpo | hyperparameter-optimization | Optuna TPE (multivariate) + Median/SuccessiveHalving pruning; periodic evaluation during training stops bad trials early |
| population-based-training | hyperparameter-optimization | Search Dyna training hyperparameters during training with Ray Tune PBT |
| quasi-random-exploration-search | hyperparameter-optimization | In exploration phase use quasi-random (low-discrepancy) search instead of Bayesian optimization: non-adaptive, better for parallelism, post-hoc analysis, and search-space redefinition |
| racing-intensification | hyperparameter-optimization | Racing: compare challengers against the incumbent on N=1,2,4... doubling instances/seeds |
| space-filling-initial-design | hyperparameter-optimization | Sobol initial-trial rule (2x parameter count, at most 1/5 of budget, at least 5) then switch to GP BO |
| tpe-density-ratio-sampling | hyperparameter-optimization | TPE: build two Parzen densities from top-γ (10%, max 25) good/bad trials and pick the max l(x)/g(x) candidate (of 24) |
| vmap-over-seeds-hparams | hyperparameter-optimization | vmap the training function itself over a seed (or hyperparameter) axis to run hundreds of trainings on one GPU |
| adams-bashforth-order-rampup | integrator-solver | Fixed-step Adams-Bashforth ramps order up from first order (Euler) with accumulated history; one function evaluation per step |
| adaptive-esdirk-error-control | integrator-solver | Adaptive stepping with embedded error estimates ESDIRK/RK (DP54, BS32, ESDIRK43 etc.) + rollback on rejection |
| auto-stiffness-switching | integrator-solver | Detect stiffness via eigenvalue estimates and auto-switch explicit/implicit solvers (consecutive-count hysteresis) |
| closed-form-vehicle-dynamics | integrator-solver | Dynamics as closed-form one-step models such as kinematic bicycle and delta models (collisions: BVH candidates + OBB) |
| dag-level-scheduling | integrator-solver | Decompose the block graph into acyclic levels (depth) and algebraic loops for single-pass ordered evaluation |
| red-black-multigrid-sor | integrator-solver | Red-black ordered SOR (2 kernels per color, in-place update) + multigrid from coarse grids, optimal relaxation factor per grid |
| rl-solver-settings-reduction | integrator-solver | Reduced MJX settings for RL: minimal solver iterations (Newton often 1) |
| structure-exploiting-integrator | integrator-solver | GNSF and lifted IRK integrators + simultaneous first/second-order sensitivities |
| velocity-verlet-quaternion-renorm | integrator-solver | Velocity Verlet (average acceleration) integration + quaternion renormalization |
| adaptive-loop-scan-saveat | jit-compilation | scan over the save-point axis; each interval a while_loop rejection loop + interpolation to hit save points exactly |
| aot-export-structural-hash-cache | jit-compilation | Disk-cache jax.export serialized artifacts keyed by symbolic AST structural hash |
| atomic-publish-cache | jit-compilation | Compile in <root>/tmp/<uuid>, publish atomically via directory rename after fsync + .committed marker |
| auto-compile-reduce-overhead | jit-compilation | When switching expression modes, auto-wrap forward in torch.compile(mode="reduce-overhead") if CUDA is available |
| cache-key-quantization | jit-compilation | Round cache keys (tolerance) down to powers of 10 to avoid cold setups |
| cached-partial-graph-traversal | jit-compilation | Cache model/optimizer graph traversal with nnx.cached_partial; only flatten state each step |
| casadi-jit-helper-functions | jit-compilation | JIT CasADi helper functions (-O3, ccache gcc) |
| chunked-unrolled-tuple-walk | jit-compilation | Traverse schedule entries as reference-holding chunk tuples + @noinline barriers + @generated unrolling |
| compile-ocp-once-to-function | jit-compilation | Convert the OCP to a function once via to_function, removing per-cycle set_value+solve rebuild cost |
| compile-step-not-loop | jit-compilation | torch.compile only one integration step (dynamic=False); keep the horizon loop in Python so curricula do not recompile |
| compile-time-constant-precompute | jit-compilation | Compute operator constants (eigenvalues, inverses) once outside tracing with jax.ensure_compile_time_eval |
| compiled-objective-reactant | jit-compilation | Trace-compile objective and derivatives with Reactant (XLA) and cache thunks per signature |
| custom-op-fake-for-compile | jit-compilation | Wrap external CUDA kernels with torch.library.custom_op + register_fake to use them without torch.compile graph breaks |
| dependency-slimming-load-time | jit-compilation | Halve load time by pruning re-exported dependencies |
| device-lto-link | jit-compilation | Whole-device-code link-time optimization with -dlto + nvJitLink |
| device-tensor-hyperparams | jit-compilation | inject_hyperparams: move float hyperparameters such as lr and b2 into optimizer state arrays to change them during training without jit recompilation |
| escape-analysis-noinline-barrier | jit-compilation | @noinline input-gathering barrier for field-store-only consumers to stop O(N^3) blowup in compiler escape analysis |
| fixed-shape-projection | jit-compilation | Apply the kernel to the whole grid so array shapes stay fixed as objects move (differentiable projection without topology change) |
| function-barrier-type-stability | jit-compilation | Type stability via Julia function barriers |
| gpu-pipeline-binary-cache | jit-compilation | Save Vulkan SPIR-V and driver pipeline caches to files to remove cold starts (strict invalidation) |
| jit-dummy-warmup | jit-compilation | Precompile all Numba JIT functions with dummy inputs before entering the real-time loop (warm-up) |
| jit-extension-version-cache | jit-compilation | JIT-build per-device C++/CUDA extensions on first use via torch.utils.cpp_extension.load and write a torch version file in the build directory… |
| jit-kernel-compile-cache | jit-compilation | CodeCache: lookups under shared_lock |
| numba-jit-enumeration | jit-compilation | Compile combination enumeration/validation loops with numba njit(parallel) and warm up in advance |
| numba-njit-hot-helpers | jit-compilation | Split only small hot formulas (thrust/torque, rotation matrices) into numba njit static functions |
| optional-jit-backend | jit-compilation | Runtime selection of numpy/numba/JAX backends |
| per-layer-compile | jit-compilation | torch.compile per transformer layer instead of the whole model (reusing identical layers cuts compile time) |
| persistent-compilation-cache | jit-compilation | Disk-persistent compile cache (+ per-XLA-fusion autotune cache) |
| precompile-workload | jit-compilation | Precompile representative calls (bode/step/feedback/minreal etc.) with PrecompileTools |
| ptx-once-driver-jit-regcap | jit-compilation | Build PTX once and only vary driver JIT options (CU_JIT_MAX_REGISTERS) to load modules per register cap |
| runtime-jit-shape-specialized-kernel | jit-compilation | Bake shape/block constants without install-time compilation; runtime JIT (NVCC/NVRTC) compile then cache |
| scalar-expression-graph-sx | jit-compilation | Accelerate scalar-heavy ops with scalar symbolic (SX) graphs |
| scan-fold-constant-graph | jit-compilation | Loop as one fold node: fixed-size graph regardless of length |
| scan-rollout-compile-time | jit-compilation | Wrap rollout, GAE, epochs, and minibatches in jax.lax.scan instead of unrolled Python for loops to cut compile time |
| self-registering-type-dispatch | jit-compilation | defaultdict.__missing__ inspects only first-seen types to register handlers; later the same type costs one dict lookup (static methods avoid binding cost) |
| serialized-executable-cache | jit-compilation | Save compiled executables per input signature with serialize_executable; the next process deserializes in a background thread and calls directly |
| shape-bucket-padding | jit-compilation | Pad variable-size data to powers of two or multiples of 10 and mask it so jit recompilations grow only logarithmically |
| skip-backward-codegen | jit-compilation | Skip backward kernel generation/compilation with enable_backward=False for kernels not differentiated |
| static-then-dynamic-recompile | jit-compilation | Compile all shapes statically at first; mark only dimensions that failed guards as dynamic and recompile once |
| torch-compile-fullgraph | jit-compilation | torch.compile(fullgraph=True, dynamic=False) forbids graph breaks and dynamic-shape recompiles |
| trace-prune-wrapper-ops | jit-compilation | Record function calls, trace back from outputs, re-execute as a DAG without wrappers and unused ops |
| type-erasure-despecialize | jit-compilation | Auto-despecialization via FunctionWrappers (AutoSpecializeCallable) removes JIT recompiles on user function/parameter type changes |
| xla-custom-call-env | jit-compilation | Get env.step as a jax function via envpool's xla() handle and jit the whole rollout |
| xla-jit-default-on-gpu | jit-compilation | Auto-enable XLA jit_compile on the TF backend with a GPU; JAX uses jax.jit for the training step |
| batched-candidate-grid-search-kernel | kernel-fusion | Evaluate all quantization clipping shrink-ratio candidates in one Triton kernel |
| cost-model-priority-fusion | kernel-fusion | Greedy fusion prioritized by estimated runtime saved (unfused-fused) when fusing a producer into all consumers, updating neighbor priorities dynamically |
| custom-kernel-dsl | kernel-fusion | Block-level custom kernels with Pallas (+ cost estimates) |
| device-side-channel-primitives | kernel-fusion | Pass communication connections into kernels as device handles and call put/signal/wait inside the kernel (compute and communication in one kernel) |
| elementwise-chain-fusion | kernel-fusion | RMSNorm + RoPE + [B,S,HD]->[B,H,S,D] transpose in one Pallas kernel (3 HBM passes to 1-2), 0 ULP in exact mode |
| epilogue-fusion | kernel-fusion | Apply eltwise, sum, binary, and scale via post-ops attributes right before accumulator store (store_accumulators_apply_post_ops) |
| epilogue-quantize-dual-layout | kernel-fusion | Write the FP8 operands (row-major + transposed) needed by the next GEMM directly in the epilogue while tiles are in registers, removing separate quantize/transpose passes |
| epilogue-quantize-next-layer | kernel-fusion | Quantize GEMM epilogue output to 4 bits directly (after smoothing-factor multiply) via warp-level max reduction and scale computation, writing the next layer's input format |
| expression-template-lazy-eval | kernel-fusion | Fuse elementwise expressions like a+b*c into one loop and one packet op via expression templates (CwiseBinaryOp etc.) + evaluators |
| fold-affine-into-weights | kernel-fusion | Constant-fold BatchNorm/scale/bias/add after conv/linear and preceding pad into weights, bias, and padding arguments |
| fused-allreduce-norm-quant | kernel-fusion | all-reduce + residual add + RMSNorm + FP8/FP4 quantization in one kernel |
| fused-cross-entropy | kernel-fusion | Compute lm_head in FP8 producing e4m3 logits; one NVRTC CUDA kernel does softcap, MTP loss, and e5m2 logit gradients in one pass |
| fused-gptq-block-kernel | kernel-fusion | GPTQ in-block column loop as one CUDA kernel |
| fused-integrator-vector-ops | kernel-fusion | Fuse consecutive vector ops inside the integrator (abs, scale, addconst, inv etc.) into one kernel (cv_usefused) |
| fused-linear-cross-entropy | kernel-fusion | LM head matmul + CE per token chunk: build only chunk logits, compute loss and gradients immediately, reuse the logit buffer |
| fused-lora-autograd | kernel-fusion | Inject fused LoRA QKV/O/MLP autograd by patching attention code strings (multi-GPU support) |
| fused-moe-grouped-gemm-permute | kernel-fusion | ScatterMoE(Triton)·SonicMoE |
| fused-norm-and-activation | kernel-fusion | Fuse RMSNorm/LayerNorm/SwiGLU/GeGLU/RoPE into row-wise Triton kernels, storing only rstd and recomputing in backward |
| fused-optimizer-kernel | kernel-fusion | Fuse Adam m/v/p updates, bias correction, weight decay, and gradient unscale into one load/store per element (ILP 4) |
| fused-parallel-projection | kernel-fusion | Concatenate q/k/v and gate/up projections reading the same input along the output axis into one wide Linear |
| fused-preprocess-kernel | kernel-fusion | Fuse crop, flip, normalize, channel transpose, and padding into one read-once write-once kernel |
| fused-quantize-transpose-kernel | kernel-fusion | Read high-precision input once and produce amax, row-wise and column-wise (transposed) quantized copies and scales in one kernel: TMA bulk copy + mbarrier multi-buffering |
| fused-residual-layernorm-single-pass | kernel-fusion | Residual add + bias + LayerNorm in one kernel |
| fused-smoother-pass | kernel-fusion | Fuse one Chebyshev step (residual diff, Dinv multiply, direction, solution update) into one pass; first step does 4 ops in 1 pass |
| fused-swiglu-per-token-quant | kernel-fusion | Compute MoE expert SwiGLU with per-token (1x32) FP8 quantization, top-k weight multiply, and clamp factors in one kernel (backward fused too) |
| fusion-by-saved-bytes | kernel-fusion | Greedily combine producer-consumer and sibling node fusions in order of memory-access bytes saved |
| generated-term-fusion | kernel-fusion | Expand equation-term tuples (time + convection + diffusion...) at compile time via generated functions, assembling one kernel per cell |
| jagged-group-scale-kernel | kernel-fusion | For MoE grouped GEMM: per-row FP8 scales for offset-delimited variable-length groups in one Triton kernel on a 2D (row block x group) grid |
| kernel-fusion | kernel-fusion | One kernel for linesearch jv=J@search, quadratic coefficients, and qacc/Ma/Jaref updates; evaluate 3 alphas at once, load lazily only inside needed branches |
| low-rank-outlier-branch-fused | kernel-fusion | SVDQuant: absorb outliers into 16-bit low-rank branches L1·L2, quantize only the residual to 4 bits |
| mingru-fused-scan | kernel-fusion | Forward/backward scan kernels fusing minGRU gate, highway, and reset (including tiled shared-memory variant) |
| multi-tensor-fused-optimizer-step | kernel-fusion | Scalar parameter updates in one multi-tensor-apply fused kernel (_fused_adamw_) |
| parallel-transformer-block | kernel-fusion | Compute attention and MLP in parallel (same input) instead of serially to widen kernel/communication fusion opportunities |
| pattern-match-subgraph-fusion | kernel-fusion | Pattern-match LayerNorm, GELU, Attention, MatMul+Add, Conv+activation subgraphs in the op graph and replace each with one fused kernel |
| register-resident-sinkhorn | kernel-fusion | Run mHC mixing-matrix Sinkhorn normalization on token-block fragments (registers) so row/column sum iterations stay in registers |
| triton-gae-kernel | kernel-fusion | One Triton program per (env, value) pair scans the horizon backward inside the kernel |
| wgrad-accumulate-into-main-grad | kernel-fusion | Fused gradient accumulation: wgrad GEMM accumulates directly into the FP32 main_grad buffer (beta=1), no separate grad tensor or add kernel |
| batch-reduce-gemm | kernel-structure | BRGeMM: sum many small A_i·B_i products given by address arrays into the same C accumulator in one kernel (C += Σ A_i B_i) |
| batched-small-system-team-per-cluster | kernel-structure | Batch-solve thousands of small local linear systems, one per team (block) |
| chunk-carry-prefix | kernel-structure | Split long sequences into chunks (kNThreads*kNItems) for block scans, carrying chunk-end prefixes in smem (prefix callback) |
| cyclic-half-sweep-gpu | kernel-structure | On GPU, distribute symmetric half pairs evenly across threads via cyclic offsets + shared-memory exchange |
| demote-loop-unique-atomics | kernel-structure | Demote atomics on addresses uniquely accessed by the loop index to load-add-store |
| embed-solver-in-graph | kernel-structure | Embed ODE, root finding, and interpolation as compute-graph nodes |
| entropy-guided-blending | kernel-structure | Switch locally to stabilizing volume integrals only where the entropy residual is positive |
| flat-instruction-tape-eval | kernel-structure | Convert expression trees into topologically sorted flat instruction arrays (op,i0,i1,i2) evaluated by one switch loop |
| flattened-multidim-thread-index | kernel-structure | Recover multi-dimensional indices from a 1D thread id via per-dimension strides (element × qp × component etc.) |
| gae-thread-per-row-vector-io | kernel-structure | GAE/V-trace as one backward-loop thread per row (env), 16-byte vector loads/stores + unrolling |
| hoist-invariant-precompute | kernel-structure | Memoize values depending only on fixed optical state (per-wavelength refractive index etc.) during an evaluation epoch; evaluate constant wavelength arrays once and broadcast |
| host-type-erasure-device-static-dispatch | kernel-structure | Type-erase dispatcher-based classes via host virtual functions; call concrete types statically inside device kernels to remove GPU virtual calls |
| interaction-list-freeze | kernel-structure | Freeze the interaction list after a given iteration instead of rebuilding every iteration |
| moe-token-align-sort | kernel-structure | Sort MoE tokens per expert via histogram + warp scan, pad to block size (single CTA, ranks kept in registers) |
| multirate-sensor-update | kernel-structure | Separate physics integration and estimation-filter update rates with accumulators |
| persistent-megakernel-taskgraph | kernel-structure | One persistent block per SM (__launch_bounds__(WORKER_NUM_THREADS,1)) |
| persistent-reduction | kernel-structure | Short reductions: one block loads the whole reduction axis into registers and reduces at once without loops (multiple variants selected at runtime) |
| persistent-tile-scheduler | kernel-structure | Persistent matmul launching only as many programs as SMs, iterating tiles with stride NUM_SMS + GROUP_M swizzle |
| reuse-diagnostic-as-rk-stage | kernel-structure | Reuse the derivative returned for step diagnostics as the RK4 first stage (k1), removing a duplicate RHS evaluation |
| scan-unroll | kernel-structure | Unroll loop bodies via the lax.scan unroll argument |
| split-k-stream-k | kernel-structure | K-axis splitting (split-K/sliced-K) and Stream-K (distribute K iterations evenly across SMs ignoring tile boundaries, then fixup reduction) |
| split-reduction-two-stage | kernel-structure | Accumulate gradient column sums into GROUP_SIZE_M partial buffers under locks (atomic_cas), then a second kernel for the final sum |
| static-array-gpu-kernel-solve | kernel-structure | SimpleNonlinearSolve based on StaticArrays and ImmutableNonlinearProblem inside KernelAbstractions.@kern… |
| thread-block-cluster-launch | kernel-structure | When small batches leave SMs idle, split one row across a cluster (16 CTAs), each does top-k, CTA0 gathers via DSMEM for final selection |
| thread-coarsening | kernel-structure | Each thread accumulates multiple elements first, then tree reduction (thread coarsening) |
| thread-local-reduction | kernel-structure | Auto-convert global atomic reductions (add/max/min) inside offload into thread-local buffer accumulation + one atomic per thread |
| tree-level-parallel-sweep | kernel-structure | Sweep the kinematic tree level by level with 8 lanes per env processing one level's links in parallel |
| warp-role-specialization | kernel-structure | Split warps in a block into notify and dispatch roles to exchange metadata and transfer payload concurrently |
| warp-shuffle-reduce-then-atomic | kernel-structure | If the warp is full, 5-step shfl_down reduction then atomics only from lane 0; otherwise plain atomics |
| weight-only-gemv-interleaved | kernel-structure | W4A16 GEMV: store 4 output rows interleaved so threads read float4 (32 int4) and dequantize in registers |
| hierarchical-kv-offload | kv-cache | Tier GPU KV out to host memory and external storage (HiCache), asynchronously reloading on reuse |
| kv-cache-architecture-reduction | kv-cache | MQA (8x less KV than GQA) + alternating local/global attention + KV sharing across 2-3 neighboring layers cut KV cache 20x+ |
| kv-cache-lowbit-quant | kv-cache | KV4: SmoothAttention (scales moving key channel outliers to the query side) reduces 4-bit KV error |
| lowrank-key-offload-value-sparse-kv | kv-cache | Low-rank key-cache compression + value-cache CPU offload + per-step sparse KV selection and on-the-fly restore |
| mla-latent-kv-compression | kv-cache | Cache K/V compressed into low-rank latent vectors with RoPE in a separate small dimension (Multi-head Latent Attention) |
| mla-weight-absorption | kv-cache | In MLA inference, absorb wkv_b into the query side (q_nope) and output side so the KV cache stays the compressed latent |
| paged-kv-cache | kv-cache | Attention reading non-contiguous KV pages directly via page tables (indptr, indices, last_page_len) |
| prefix-cache-block-hash | kv-cache | Prefix KV reuse via hash chains of block content + parent block hash; zero-refcount blocks are LRU eviction candidates |
| prefix-cache-reset-on-weight-sync | kv-cache | On weight sync, flush the generation engine's prefix cache and wait overlapped with the transfer |
| radix-tree-prefix-cache | kv-cache | Share KV pages keyed by token sequences in a radix tree with node splitting, lock_ref, and per-policy eviction (LRU/LFU/FIFO) |
| selective-recompute-kv-blend | kv-cache | Concatenate KV fetched from non-prefix positions and recompute only the few tokens with large cross-attention error (CacheBlend) |
| shared-prefix-kv-store | kv-cache | Offload rollout prefix KV blocks to external shared storage to dedupe across requests/replicas, reset on every weight update |
| static-kv-cache-inplace-update | kv-cache | Preallocate max-length KV cache and overwrite positions via dynamic_update_slice for fixed shapes (no realloc/concat), with choice of K sequence-axis position |
| swa-bounded-replay | kv-cache | Without an SWA KV cache, recompute only the last 128 tokens and clip the window into the replay span: approximate SWA cache with recompute cost constant in context length |
| async-dispatch-no-sync | launch-sync | Split the batch into num_substeps and enqueue the next forward_backward before awaiting the previous result to keep the remote GPU pipeline full |
| async-stream-partitioning | launch-sync | Group the graph into device execution partitions and schedule streams so independent partitions run concurrently (synchronized only by timeline fences) |
| auto-stream-assignment | launch-sync | Topologically sort the operator graph, assign streams only to GPU-contributing nodes, reuse producer streams (minimal sync) |
| batched-apply-fetch-once | launch-sync | Synchronize all body/joint state once per step as one gpu_apply_* batch and one gpu_fetch_* batch; assert on ordering violations |
| batched-host-scalar-reads | launch-sync | Gather CUDA tensor bool()/isinf check values into one D2H copy at trace start; checks read the copy |
| cuda-graph-node-param-patch | launch-sync | Compare only changed pointers among captured graph kernel-node args, update node params, and replay (no recapture) |
| cuda-graph-scope-selection | launch-sync | Choose between whole-iteration (fwd+bwd) graphs and per-layer scoped graphs (TE attn, mlp, moe_router) |
| device-loop-krylov | launch-sync | Right-preconditioned GMRES Arnoldi via lax.fori_loop and restarts via lax.while_loop: no host round trips |
| epoch-flag-double-buffer | launch-sync | Increment a flag value per call (generation) and alternate scratch by flag%N, removing buffer init/cleanup phases |
| fast-collective-init-redis | launch-sync | NCCL group init via Redis instead of TCPStore and reordered group creation cut barriers from O(n²) to O(n) |
| flag-in-data-protocol | launch-sync | Put data and flags in the same atomic store unit for fence-free receive confirmation (LL, LL128) |
| generated-arg-marshalling | launch-sync | Generate and persistently cache per-signature Python for kernel arg setup and enqueue (removes per-arg interpretation overhead) |
| group-aggregated-collectives | launch-sync | Batch multiple collectives with ncclGroupStart/End to run at once (amortizing call overhead) |
| hybrid-sleep-spin-timer | launch-sync | In periodic executors sleep for long waits and yield-spin for the final 1 ms to keep precise periods |
| lazy-graph-eval-batching | launch-sync | Accumulate the graph lazily then eval: balance between too-frequent evals (fixed overhead) and too-large graphs |
| multi-tensor-apply | launch-sync | Pack many tensor addresses/sizes into a kernel-arg struct (max 110/64/48/36/30 per depth) to apply the optimizer to all tensors in one launch |
| padded-shape-bucket-cudagraph | launch-sync | Capture CUDA Graphs per batch-size bucket (padded sequences), include sampling and verification in the graph, I/O via fixed pinned host buffers |
| programmatic-dependent-launch | launch-sync | Overlap the previous kernel's tail with the next kernel's prologue via PDL (griddepcontrol / cudaGridDependencySynchronize) |
| response-cache-bitvector | launch-sync | Cache per-step repeated tensor negotiation results; ranks agree via bitwise AND of cache bits only |
| sitl-lockstep | launch-sync | Lockstep with PX4 SITL (physics waits until actuator messages arrive) |
| synthetic-warmup-zero-lr | launch-sync | Before measuring, run training steps with fake batches, lr 0, beta 1 to finish kernel selection, graph capture, and allocation, then restore state |
| throttled-host-logging | launch-sync | Throttle history/log/checkpoint/result writes via log_every/output_every/serialise_every |
| whole-sampling-loop-graph | launch-sync | At inference capture all reverse diffusion steps (including RNG and context embeddings) in one graph |
| approximate-jacobian-preconditioner | linear-algebra | ASM+ILU(k) preconditioning with an approximate (low-order) Jacobian dRdWTPC, GMRES |
| approximate-minimum-degree-ordering | linear-algebra | Block-size-weighted approximate minimum degree (AMD) elimination order on the block graph; quotient graph avoids explicit fill |
| batched-block-diagonal-solve | linear-algebra | Gather many independent small systems into block-diagonal CSR for cuSOLVER batched QR (symbolic analysis reused once) |
| batched-input-gemm-recurrence | linear-algebra | For the linear recurrence x[k+1]=A x[k]+B u[k], compute all B·u in one GEMM first |
| block-tridiag-iterative-refinement | linear-algebra | Residual-based iterative refinement of the condensed block tridiagonal solve |
| colored-iterative-ilu-level-trsv | linear-algebra | GPU-parallel ILU: factorization via dependency-graph coloring + multiple sweeps (iterative convergence), triangular solves via level scheduling (exact in one pass) |
| dense-lu-cusolver | linear-algebra | Dense influence-matrix LU via cuSOLVER getrf/getrs (workspace allocated once) |
| fill-reducing-reordering | linear-algebra | Renumber via AMD/ND/RCM before factorization to reduce fill-in and bandwidth |
| geometric-multigrid-preconditioner | linear-algebra | Octree geometric multigrid PCG (Chebyshev-block Jacobi smoothing) |
| gp-predictive-precompute | linear-algebra | Precompute factorizations (Cholesky etc.) for GP prediction once after training, fix them under jit, reuse across tens of thousands of acquisition evaluations |
| hessenberg-shifted-solve | linear-algebra | Reduce A to Hessenberg once; solve (A-wI)\B per frequency in O(n²) with Givens rotations |
| incremental-cholesky-update | linear-algebra | Add pivots one at a time with block rank-1 updates of L and L^-1 (full recompute on failure) |
| jacobi-preconditioner | linear-algebra | Jacobi preconditioning with inverse diagonal (0 mapped to 1): diags on the assembled path, elementwise product on the matrix-free path |
| jacobian-reuse-heuristic | linear-algebra | Modified Newton (JacobianReuse) adaptively reuses Jacobian and LU factorization by residual reduction rate, age, and size thresholds |
| lazy-eigendecomposition | linear-algebra | O(n^3) eigendecomposition only once every few generations |
| lu-symbolic-reuse | linear-algebra | Reuse symbolic analysis of sparse LU (lu! reuse_symbolic=true); refactor from scratch when structure changes |
| matrix-free-amg-transfer | linear-algebra | In AMG V-cycles skip building transfer operators P/R; per-aggregate restrict/broadcast (1/sqrt(w)), only coarse A in Int32 CSR |
| matrix-free-preconditioned-gmres | linear-algebra | Matrix-free products via interaction lists + block (MATCON)/Jacobi preconditioned GMRES, loose residual reduction (0.1) |
| multi-rhs-single-factorization | linear-algebra | Solve both right-hand sides of arc-length continuation in one backslash |
| nested-order-qr-reuse | linear-algebra | Factor the observation matrix by QR once; solve every order n with the leading block R[:n,:n] |
| offline-operator-precompute | linear-algebra | Precompute factorizations (QR/LU) and evaluation matrices at init; each step only applies them |
| partial-eigensolve-subset | linear-algebra | Partial eigensolves for only the needed modes (subset_by_index/value) |
| prior-regularized-reconstruction | linear-algebra | Reconstruction regularized by a singular-value prior + noise |
| r-only-qr-compression | linear-algebra | Compress long-data Hankel matrices by computing only the R factor (mode="r") |
| randomized-svd-auto-switch | linear-algebra | Auto-select randomized SVD by complexity estimate |
| randomized-svd-subspace-iteration | linear-algebra | Compute only r modes with parallel randomized SVD using oversampling + q power iterations |
| register-tiled-cholesky | linear-algebra | Blocked left-looking Cholesky with 16/32-lane register tiles, storing only the lower triangle packed in shared memory |
| schur-complement-parallel-solve | linear-algebra | Parallel direct solve/multigrid eliminating processor-interior DOFs and solving only the boundary Schur complement globally |
| single-block-lp-solver-in-smem | linear-algebra | Small LP (constraints NC, variables NV compile-time constants) in one thread block's shared memory: affine-scaling interior point fixed 5 iterations + cuSolverDx posv, cu… |
| sparsity-pattern-from-mesh | linear-algebra | Build the Jacobian sparsity pattern directly from mesh adjacency and pass it as jac_prototype |
| symbolic-numeric-split | linear-algebra | Symbolic phase (pattern) of sparse products/factorizations once, repeat only the numeric phase |
| triplet-then-sparse | linear-algebra | Preallocate COO triplet arrays at max size in the element loop, then sparse() once |
| warm-started-eigenbasis-power-iteration | linear-algebra | Update via one power iteration + QR from the previous eigenbasis instead of eigh every step (SOAP) |
| bf16-autocast-inference | low-precision-training | bf16 autocast inference on CUDA only, explicitly disabled on CPU |
| bf16-autocast-no-scaler | low-precision-training | autocast(bf16) on bf16-capable GPUs: no GradScaler needed, GradScaler only for fp16; allow TF32 matmul/cuDNN |
| bf16-matmul | low-precision-training | bfloat16 Dense layers on A100 and newer GPUs |
| fp32-lora-grad-bf16-gemm | low-precision-training | Only LoRA params and grads in FP32; GEMM inputs BF16 with FP32 outputs only (no full FP32 activation copies) |
| fp32-master-weights | low-precision-training | FP32GradientAccumulator: FP32 weight copies and FP32 grads as views into one large flat buffer |
| fp8-activation-cache-bf16-moments | low-precision-training | In FP8 training, activations saved for backward are FP8 (Linear input after attention is E5M6 |
| fp8-delayed-scaling | low-precision-training | Roll per-tensor amax history (default 1024) and set next-step scale by max/most_recent |
| fp8-dynamic-scaling-granularity | low-precision-training | FP8 training dynamic scaling granularity recipes: per-tensor (cuBLAS) |
| fp8-fine-grained-block-scaling | low-precision-training | MoE grouped GEMM in FP8: weights with 128×128 block scales |
| fp8-promote-accumulate-fp32 | low-precision-training | Two-level accumulation: briefly use the imprecise FP8 PV MMA accumulator (Ada/Hopper), then move to FP32 registers |
| fp8-rollout-bf16-train | low-precision-training | Train in BF16; rollouts use weights block-FP8 quantized at every policy update |
| grad-scaler-skip-detect-no-sync | low-precision-training | Detect skipped steps via GradScaler scale decrease (get_scale before the first step does no sync) |
| int8-matmul-training-aqt | low-precision-training | Quantized einsum: int8 operands via lax.dot_general(preferred_element_type=int32) |
| intranode-ep-fp8-finegrained-recompute | low-precision-training | Combination of intra-node expert parallelism + memory-efficient PP schedule + FP8 mixed precision + fine-grained recomputation |
| low-precision-then-heal | low-precision-training | Train mostly in NVFP4 and switch to FP8/MXFP8 at the end (HEALING_ITER) to recover quality |
| low-precision-training | low-precision-training | StaticCapture includes autocast (fp16/bf16) + GradScaler inside the graph; AMP support decided from model meta |
| mxfp8-block-scaled-training | low-precision-training | Block-scaled quantization: MXFP8 has an E8M0 scale per 32 elements, NVFP4 an E4M3 scale per 16 + FP32 global scale |
| nvfp4-pretraining-recipe | low-precision-training | NVFP4 pretraining: 16-element block E4M3 scales + FP32 tensor scale |
| nvfp4-two-level-block-scaling | low-precision-training | NVFP4: two-level 16-element block E4M3 scale + FP32 per-tensor global scale; weights use 16x16 2D block scales (same scale when transposed) |
| same-autocast-rollout-update | low-precision-training | Use the same autocast for rollout inference and updates to avoid PPO ratio noise; TF32 by default |
| stochastic-rounding | low-precision-training | When writing FP32-computed updates into BF16 weights, stochastic rounding by comparing the low 16 bits with uniform noise (no FP32 master weights) |
| value-hash-stochastic-rounding | low-precision-training | Generate stochastic-rounding noise by multiply/xorshift hashing bits of 4 values + position instead of stateful RNG: deterministic and stateless |
| z-loss-logit-regularization | low-precision-training | Suppress output logit magnitude with a logsumexp² term (z-loss, 1e-4) |
| achievable-peak-measurement | measurement | Use measured achievable matmul TFLOPS (MAMF) and sustained TFLOPS (MSMF) instead of theoretical peak as the MFU denominator |
| adaptive-iteration-count | measurement | Predict iteration count to fill min_time×1.4 from the previous run time; grow 10x when too short |
| allocated-device-seconds-incl-idle | measurement | Device-seconds sum actual allocated device time inside the measured window (including idle allocation), not peak×time; explain concurrency, idle spans, retries |
| background-telemetry-sampler | measurement | Sample power and clocks every 20ms on a thread separate from the measurement loop and attribute each iteration to clocks (no per-iteration sync) |
| blocking-kernel-launch-queue | measurement | Block the stream with a 1-thread blocking kernel spinning on a mapped host flag, queue the measured launches, then release |
| bootstrap-change-detection | measurement | Judge change vs previous baseline by bootstrap t-test (p<0.05) and whether the relative-change confidence interval exceeds the noise threshold (±1%) |
| bus-bandwidth-metric | measurement | Report collective time as bus bandwidth corrected by per-op factors such as 2(n-1)/n for direct comparison with hardware limits |
| commit-pinned-bench-options | measurement | Benchmark reproducing the same scene as past releases by switching options per commit timestamp |
| complete-case-throughput-protocol | measurement | Headline = complete cases / campaign wall clock; timer starts before preprocessing and H2D and includes normalization, features, all chunks, inverse transform, result return to host, and sync |
| counter-multiplex-vs-rerun | measurement | When counters are insufficient, split groups and multiplex (accepting error), or rerun reproducible work several times without multiplexing |
| crossing-cost-split | measurement | bench reports per-function original ns and port-only (port_ns) |
| differential-flamegraph | measurement | Differential flame graph merging before/after folded stacks to color increases/decreases (normalized by total samples) |
| dof-normalized-perf-index | measurement | Performance metric normalized by DOFs and RHS calls (time/DOF/RHS, PID) |
| exact-count-budget-guard | measurement | Use deterministic count budgets (allocation count etc.) instead of noisy timings as regression criteria |
| frozen-holdout-sizes | measurement | Fix 6 held-out problem sizes before tuning and measure only after tuning to check overfitting |
| goodput-badput-accounting | measurement | Decompose total time into productive training fraction (goodput) and init/data/checkpoint/interruption losses (badput); record anomalous step-time deviation |
| gpu-context-warmup | measurement | Per-rank GPU selection (rank % gpu_per_node) + warm up the CUDA context with small matmul/QR/SVD |
| gpu-cpu-clock-regression | measurement | Incremental linear regression (Deming) correction when converting GPU timestamps to the CPU clock |
| gpu-partition-mode-sweep | measurement | Measure throughput per GPU partition mode (SPX/CPX, NPS) and choose differently for single vs multi-GPU |
| harness-overhead-calibration | measurement | Run an empty command 50 times to measure shell spawn time and subtract it from all measurements |
| hot-batch-size-prediction | measurement | For hot measurements, predict and grow batch repeat count to the target time, removing timer resolution issues |
| instruction-count-ci-benchmark | measurement | CI benchmarks on CPU instruction counts instead of time (CodSpeed simulation |
| interleaved-ab-measurement | measurement | Alternate two git refs on the same machine without storing baselines (fresh interpreter |
| jittered-sampling-interval | measurement | Jitter sampling intervals exponentially to avoid aliasing with periodic work; correct drift by accumulating target times |
| l2-flush-before-timing | measurement | Invalidate device caches (invalidate_caches) before measuring candidate kernels to prevent optimistic results from data left in L2 |
| linear-sampling-slope-estimate | measurement | Grow repetitions per sample as d,2d,..,nd and estimate per-call cost from the time-vs-repetitions slope (removes constant overhead) |
| live-scoped-perf-graph | measurement | Scoped timer graph + print long-running sections (over 5 s) live during execution |
| machine-noise-control | measurement | Check/set turbo off, SMT off, isolcpus, C-states, fixed GPU application clocks, and log throttle reasons |
| malloc-counting-benchmark | measurement | Implement google-benchmark MemoryManager with glibc mallinfo2 to report allocation count and bytes per benchmark |
| measured-tuning-constants | measurement | Set work-partition constants by measurement and document the evidence (machine, model, % difference) |
| memory-access-count-scoring | measurement | Count per-thread global/shared memory reads/writes in a simulator and compare with bounds |
| mesh-independence-sweep | measurement | Auto-rerun coarse→medium→fine; trust the coarser grid if adjacent Cd differ within 2% |
| mfu-accounting | measurement | estimate_mfu: PaLM formula 6N + 12LHQT FLOPs/token vs A100 bf16 312 TFLOPS |
| microbench-calibrated-machine-model | measurement | Fill instruction throughput/latency DB from ibench/asmbench microbenchmarks and import PMEvo results |
| model-size-ladder | measurement | Choose the accuracy-speed tradeoff from 8 model size tiers |
| n-trial-mean-accuracy-benchmark | measurement | Claim target accuracy as the mean over n=200 runs; save the full code with logs |
| negative-result-ledger | measurement | Keep a failure ledger (rejection reason + reopen condition) |
| noise-convergence-stopping | measurement | Stop sampling at 0.5% relative stddev or when noise stabilizes (window 64) and the entropy slope converges |
| noise-source-warnings | measurement | Check CPU frequency governor, ASLR, SMT state and warn about noise; help rerun with ASLR off |
| opt-merge-requires-benchmark | measurement | Optimized kernels merge only with documented measurable benchmark gains; reference kernels are deliberately kept simple |
| optimization-barrier-asm | measurement | Bind values as input/inout operands of empty inline asm to block compiler dead-code elimination and constant propagation |
| pacing-lag-report | measurement | Real-time pacing loop logs per-step lag vs target and reports whether it was honoured, also to a sidecar |
| per-call-speed-enable-guard | measurement | verify times per-call cost and refuses enable if Rust is slower (only --force bypasses) |
| performance-profile-aggregate | measurement | Normalize per-workload time-to-target by ratio τ to the best submission and rank by area of the cumulative distribution ρ(τ) |
| pin-gain-with-test | measurement | Prove performance gains with before/after numbers and pin fixable numbers (bounds, encode counts, caps) in tests next to the code |
| pin-threads-same-core-type | measurement | Pin parallel benchmarks to one core type (P/E) with one thread per core |
| profiler-warmup-active-window | measurement | Record only a short active window after warmup (time, iters), aligning ranks by rounding the start iteration |
| randomized-env-offset | measurement | Insert a random 0-4096-byte env var per run to average out stack alignment and memory layout bias |
| record-replay-telemetry | measurement | Telemetry record, replay, and comparison (diff/compare/report) |
| repetition-aggregate-stats | measurement | Aggregate mean, median, stddev, and coefficient of variation over repetitions, with an option to report aggregates only |
| robust-outlier-warning | measurement | Detect modified Z-score outliers (10x 1.4826·MAD) and abnormally slow first runs; recommend warmup and cache priming |
| scheduling-only-autotune | measurement | Auto-tune only quality-neutral scheduling knobs via deterministic replay |
| scoped-timing-profile-first | measurement | Split time ranges into startup (import, build, compile), warm steps, graph replay, render, transfer, and memory |
| setup-warmup-outside-timer | measurement | Checkpoint load, runtime init, compilation, and warmup are outside the measurement |
| significance-tested-perf-compare | measurement | Judge significance of the two-sample mean difference with a z-test (95%, 1.645) in perf comparisons; gc.collect twice before running; record git sha, diff, platform |
| soak-memory-cap-test | measurement | In long soak runs log RSS, threads, FDs to CSV every 10 s; exit code 2 when limits are exceeded |
| speedup-benchmark-script | measurement | Print sim-time/wall-clock speedup, step time, and throughput as mean ± stddev over repeats |
| staticcheck-model-vs-measurement | measurement | Run the same kernel through model prediction and measured benchmark (likwid perfctr) to check model error |
| structured-run-event-log | measurement | Log INIT_START, RUN_START, EVAL_ACCURACY, RUN_STOP as standard keys with samples_count |
| sustained-bandwidth-ceiling | measurement | Sustained memory bandwidth ceiling: arrays 4x+ cache size, skip first iteration, best time (bytes per kernel: 2/2/3/3 arrays) |
| sync-wallclock-latency | measurement | Measure latency with cuda.synchronize + time_ns around each iteration, excluding warmup rounds |
| system-state-pinning-for-bench | measurement | Per run: drop page cache, lock GPU clocks, record topology, then repeat NEXP times |
| tail-latency-budget-report | measurement | Report mean/median/p95/max solve time and abnormal-status count against the control-cycle budget |
| thread-count-scaling-sweep | measurement | Perf test sweeps threads 1..logical cores, writes steps/s to CSV as a scaling curve |
| throttle-aware-sample-discard | measurement | Discard samples when SM clock drops below a threshold of base clock and wait to recover (exponential backoff) |
| time-to-target-untimed-eval | measurement | Time-to-target measurement: timestamp after cuda.synchronize each step (DDP syncs time across ranks) |
| tsc-timestamp-calibrated | measurement | Read invariant TSC (rdtsc/cntvct) directly, calibrate scale and min resolution against wall clock at startup |
| tukey-outlier-classification | measurement | Classify outliers as mild/severe with Tukey fences (1.5/3 IQR) and report |
| zero-cost-opt-in-timing-wrapper | measurement | Timing wrapper returns the original function unless env var QUARTO_REPORT_PERFORMANCE_METRICS is set |
| aa-inplace-streaming | memory-layout | Lattice Boltzmann AA pattern: in-place collision and streaming in one buffer |
| ad-preparation-reuse | memory-layout | DifferentiationInterface prepare_*: build AD preparation and work buffers once, then reuse |
| aosoa-batch32 | memory-layout | AoSoA: 32 constraints per batch struct as [32] arrays, 128/256-byte aligned; lane i owns element i |
| arena-allocator-no-malloc-hotpath | memory-layout | Single arena split into head (transient), temporary (scoped), tail (persistent); no runtime malloc |
| atomic-ring-slot-reservation | memory-layout | Reserve contiguous shared ring-buffer slots with one atomicAdd, checking only last-slot availability |
| batch-state-rows-memory-by-threads | memory-layout | mjBatch: sim state as nsim x nstate row table, mjData per thread (memory scales with threads), bitwise identical to serial loop |
| batched-preallocated-search-tree | memory-layout | Preallocate tree arrays with num_simulations+1 nodes, UNVISITED index mask, batched node writes via batch_update |
| binned-memory-pool | memory-layout | Device memory pool reusing freed blocks binned by exponent + top mantissa bits of size |
| blocked-to-striped-exchange | memory-layout | BlockLoad/BlockExchange: coalesced striped global reads, smem transpose to blocked per-thread items |
| buffer-cache-page-aligned | memory-layout | Page-aligned allocations + size-bucketed buffer cache reuse, reclaim under memory pressure, small buffers from heap |
| cache-hint-loads | memory-layout | Stream (__builtin_nontemporal_store) + FlushStream (sfence) to avoid cache pollution by write-once outputs |
| cache-rho-at-insertion | memory-layout | Compute rho=1/(s·y) once on pair insertion and store in the circular buffer |
| channels-last-cudnn-benchmark | memory-layout | channels_last memory format + cudnn.benchmark (experimental toggle via env var) |
| chunked-assembly | memory-layout | Assemble cells in chunks under a memory cap |
| chunked-broadcast-geometry-queries | memory-layout | Split point x face broadcast computation into chunks under a memory cap (~5e5 elements) |
| coalesced-thread-mapping | memory-layout | Remap thread-to-element so a warp accesses consecutive addresses (coalescing) |
| coarse-re-grid-polar-interp | memory-layout | Fast polars at arbitrary Re by interpolating precomputed, disk-cached T1 polars on a fixed coarse Re grid (10k-3.2M) |
| compact-solver-body-array | memory-layout | Only awake dynamic/kinematic bodies in a contiguous SolverBody array (static and sleeping use a dummy) |
| compile-time-fixed-eigen-newton | memory-layout | Stack-resident fixed-size Eigen Newton loop with dimension N fixed by template (zero heap allocation) |
| coop-lanes-obs-write | memory-layout | Lane 0 runs the sim; 8 lanes per env split the observation write for coalesced stores |
| copy-elision-call-inputs | memory-layout | Elide copy nodes that only assemble CALL inputs; pass original argument pointer + offset (codegen) |
| count-scan-write-two-pass | memory-layout | Count neighbors kernel, exclusive_scan for offsets, rerun search to write IDs (variable-length output without atomics) |
| csr-row-kernels | memory-layout | Convert sparse matrix CSC to CSR + row (cell) oriented kernels |
| data-tiling-packed-layout | memory-layout | Pack matmul operands into contiguous M0xK0 / N0xK0 tiles (mmt4d) so the microkernel does only sequential vld1q |
| device-resident-static-geometry | memory-layout | Tensorize static obstacle geometry once, keep it device-resident, run per-step collision checks on device |
| dict-api-over-array | memory-layout | Key-addressed state container backed by a numpy array; noise and updates as vector ops on .matrix |
| direct-collate-into-output | memory-layout | Collate via torch.stack/cat(out=) into preallocated buffers in a shared-memory arena (no intermediate batch copy) |
| enum-execution-cursor | memory-layout | Execution cursor field as value-type Enum/Int instead of reference Symbol: removes atomic store barriers, enables LLVM store merging |
| event-gated-workspace-pool | memory-layout | Workspace buffer pool per device and dtype; record a CUDA event on release |
| expand-field-domain-randomization | memory-layout | mjb_expand expands only needed model fields to per-sim arrays (rest shared), mjb_setConst updates derived constants |
| fixed-capacity-ring-buffer-nearest | memory-layout | Fixed-capacity ring buffer + binary search on monotonic timestamps (no allocation), toArray cached by dirty flag |
| flat-comm-buffer-views | memory-layout | Per-rank blocks as views of one flat 64B-aligned buffer, single all_gather_into_tensor |
| flat-state-eigen-map | memory-layout | Controller internal state (filters, adaptive gain matrices) in one flat vector, viewed as matrices via Eigen::Map, passed to odeint at once |
| flatten-params-single-vector | memory-layout | flatten: concatenate all parameters into one vector so transforms run on a single large array (fewer small-tensor kernel calls) |
| float4-pack-spare-lane | memory-layout | Store vec3 as float4 with a scalar (min impulse, response) in the spare w lane: one 16-byte vector load |
| frequent-directions-sketch | memory-layout | Streaming gradients into a frequent directions sketch (dim columns of memory) |
| geometric-result-buffer-growth | memory-layout | Grow the result buffer in chunks estimated from remaining time fraction |
| gpu-memory-presizing | memory-layout | Presize PhysX GPU memory (contact/pair buffer capacity) per task via sim_config |
| grow-only-buffer-reuse | memory-layout | Pinned and GPU buffers only grow, never shrink (no reallocation or device sync); only host buffers have a shrink threshold |
| heat-based-tiered-residency | memory-layout | Place weights across VRAM/RAM/disk tiers by measured access frequency (LRU + pinned hot set) |
| hierarchical-state-views | memory-layout | Submodels share views into the parent flat state vector |
| immediate-mesh-batching | memory-layout | Batch all glyphs of a string into one mesh, one draw call |
| indirection-buffer-conv | memory-layout | Convolution as GEMM (igemm) fed by an input-pixel pointer array instead of im2col copy; padding points to a zero buffer |
| inplace-addmm-no-temp | memory-layout | Block error propagation W -= E·H via torch.addmm(out=W, alpha=-1): no product temp buffer, no row tiling needed |
| inplace-rhs-remake | memory-layout | In-place f(du,u,p) form + remake to minimize allocation when rebuilding problems |
| isbits-immutable-outputs | memory-layout | Outputs as stack-allocated isbits immutable structs |
| iterative-butterfly-twiddle-rom | memory-layout | Single-butterfly iterative FFT + quarter-wave twiddle ROM + power-of-two strides as shifts |
| jax-ring-replay-buffer | memory-layout | Fixed-size pytree ring buffer (.at[idx % size].set) + on-device uniform sampling |
| kv-cache-16b-interleaved-layout | memory-layout | K cache as [B,H,Dh/x,L,x] (x = elements per 16 bytes) so each thread does 16B vector loads |
| l1-no-allocate-epilogue | memory-layout | .L1::no_allocate cache hint on epilogue output stores (no L1 pollution from non-reused writes) |
| l1-no-allocate-streaming-load | memory-layout | Read-once remote/streaming data via ld.global.nc.L1::no_allocate to avoid L1 pollution |
| l2-evict-first-streaming-loads | memory-layout | Read-once weights with L2 evict_first hint to keep reused data (activations, outputs) resident |
| layout-transpose-elimination | memory-layout | Remove mutually inverse permute/transpose pairs; sink permutes toward elementwise layer inputs to expose cancellations |
| lazy-chunked-field-cache | memory-layout | Compute and cache 3D field chunks only on first access (bitset) |
| lazy-representation-cache | memory-layout | Track multiple representations (quaternion, Euler, rotation matrix, int/float) with state bits, convert on demand |
| licm-global-loads | memory-layout | Hoist loop-invariant global loads into locals outside the loop, store once at the end |
| linear-in-features-model-matrix | memory-layout | Evaluate motor ODE as one product of a constant matrix (built on parameter change) and feature vector (ω, i, u, ω·i) |
| list-append-then-stack-rollout | memory-layout | Accumulate rollout outputs with per-step list append and one final stack instead of tensor cat (O(T^2) copies) |
| locality-renumbering | memory-layout | Renumber elements (e.g. Morton order) for memory locality; adopt only if better by a margin |
| lru-cache-evict-callback | memory-layout | Fixed-capacity LRU cache with eviction callback that frees GPU resources |
| masked-fixed-shape-state | memory-layout | Variable object/road-point counts as max-size arrays + valid mask (MaskedArray), ops via where |
| matrix-free-operator-reused-scratch | memory-layout | Cython matvec wrapped as LinearOperator instead of a sparse matrix; face scratch reused, output freshly allocated |
| memory-budgeted-tiling | memory-layout | Ray tile size fitted to the device memory budget |
| modid-cache-invalidation | memory-layout | Cache invalidation via modification counter |
| nccl-aligned-bucket-padding | memory-layout | Align parameter starts to 64 elements, pad bucket ends to lcm(DP, 128[, 2^16]) for even DP split and NCCL bandwidth |
| neighbor-format-dense-sparse | memory-layout | Choose neighbor list format: Dense ([N,max]) / Sparse (pair list) / OrderedSparse (i<j half) |
| no-copy-result-containers | memory-layout | Extend result containers without copying via _copy=False |
| nogc-hot-path | memory-layout | Mark hot paths @nogc pure to forbid GC allocation |
| npu-friendly-tensor-layout | memory-layout | Convert to accelerator-preferred layout: (B,S,C) to (B,C,1,S), Linear to 1x1 Conv2d |
| numba-jitclass-scalar-unpack | memory-layout | Numba @jitclass state/parameter structs, unpacked scalar aero derivatives, precomputed inverse inertia tensor |
| object-memory-pool | memory-layout | Fixed-size element memory pool |
| objective-memo-cache | memory-layout | Compute objective/constraint values + gradients (+ Hessian) together, only when decision variables change |
| offline-memory-plan | memory-layout | Compile-time static block memory plan (StaticPlanBlockMemory), hoisted global buffer allocation, free after last use |
| offline-weight-repack | memory-layout | Pack RHS (weights) once into nr x kr blocks with column sums, scales, bias attached (rhs packing kernel) |
| owned-alias-inplace-lu-refactor | memory-layout | Pass alias_A=true on an owned buffer copied once, so dense LU refactorization runs in place (lu!), removing O(n^2) per-iteration allocation |
| pad-strides-to-alignment | memory-layout | Pad axes when M/N/K are not tensor-core multiples to use tensor cores (TC_OPT=2), PADTO 32 in BEAM |
| pad-to-multiple-bound-shapes | memory-layout | Pad sequence length to multiples of 128 to bound kernel/cache shape count |
| particle-budget-cap | memory-layout | Preallocate max particle count + remove static particles each step |
| per-eltype-cell-store | memory-layout | Flatten heterogeneous signal ports into contiguous per-leaf-type arrays (CellStore), offsets stored in fields |
| per-op-buffer-presizing | memory-layout | Measure per-operator max output size with enable_memory_stats, presize via bytes_per_sample_hint |
| per-thread-scratch-buffers | memory-layout | Preallocate per-thread scratch buffers (maxthreadid of them) |
| pinned-reduction-buffer-reuse | memory-layout | Reallocate device/pinned host reduction buffers only when size grows; fall back to pageable memory if pinning fails |
| preallocated-batch-slots | memory-layout | Preallocate pipeline output memory as (batches_ahead+2) slots, rotating a CUDA stream and event per slot |
| preallocated-derivative-buffer | memory-layout | Create derivative vector buffer on first call, write slices in place afterwards |
| preallocated-out-reductions | memory-layout | Write reward terms into a preallocated [N, terms] buffer via out=, allocation-free sum(out=)/add_(alpha=dt), skip zero-weight terms |
| precomputed-airfoil-maps | memory-layout | Interpolate 2D airfoil aerodynamics from precomputed maps (viscous coupling) |
| rank-grouped-scatter-add | memory-layout | In a DSL forbidding repeated indices, group same-location entries by rank and assemble with a few set ops |
| registration-cache-lru | memory-layout | Reuse RDMA memory registrations (pinning, key issue) via interval tree + LRU registration cache |
| replicated-smem-table-bank-conflict | memory-layout | Replicate a small codebook (256x8) 8 ways in shared memory, rotated per lane: no bank conflicts on random lookups, +1 padding on input tiles |
| reusable-workspace-inplace | memory-layout | Prebuild and reuse workspace objects for lsim!/bodemag! (one per thread) |
| scratch-object-reuse | memory-layout | After GIL release, each concurrent call borrows a scratch buffer from a pool and returns it (zero steady-state allocation) |
| shared-model-params-unbatched | memory-layout | Store per-env-identical model constants (link, DOF info) once without env axis; batch only under domain randomization |
| simd-element-packing | memory-layout | Blocked memory formats nChw16c (AVX-512) / nChw8c (AVX2): channels grouped by vector width, contiguous |
| size-adaptive-shift-strategy | memory-layout | Ring buffer shift branches on frame size: small uses 2-kernel cat (latency bound), large uses per-slot copy (bandwidth bound) |
| smem-row-padding | memory-layout | Pad shared-memory tile rows by vector length (storage_align factor=8, offset=vec_len) to avoid bank conflicts |
| smem-swizzle-bank-conflict | memory-layout | XOR low shared-memory index bits with row bits (128B line, 128-bit vectors) to remove bank conflicts; rows shorter than 128B swap every N rows |
| software-prefetch-distance | memory-layout | Portable Prefetch (_mm_prefetch T0 / __builtin_prefetch), FlushCacheline and Pause functions |
| sort-by-world-for-locality | memory-layout | Reorder SoA position/velocity/density arrays in cell-sorted order (reorderDataD) so neighbor loops read contiguously |
| space-filling-curve-ordering | memory-layout | Sort, store and partition elements by space-filling-curve linear id |
| sparse-hierarchical-snode | memory-layout | Hierarchical sparse data structure of stacked dense/bitmasked/pointer/dynamic nodes with active block list generation (listgen) |
| sparse-key-search-over-dense-table | memory-layout | Sorted key search instead of a dense (2^D+1)^3 lookup table |
| static-size-preallocated-buffers | memory-layout | MVector sized by panel count as type parameter + LazyBufferCache preallocation |
| static-small-matrices | memory-layout | Small states and Jacobians as stack-allocated StaticArrays (SVector/SMatrix) |
| stmatrix-tma-epilogue | memory-layout | Write accumulators to padded shared memory with stmatrix, then TMA bulk store |
| stream-aware-memory-pool | memory-layout | cudaMallocAsync/cudaFreeAsync with memory pools |
| streaming-no-allocate-access | memory-layout | Single-pass data via ld.global.L1::no_allocate (non-temporal) loads to avoid cache pollution |
| symmetric-heap-pgas | memory-layout | Symmetric heap with buffers at the same offset on every GPU: remote address = offset addition |
| transpose-hoisting-data-format | memory-layout | AST optimization keeping NCHW<->NHWC transposes only at the boundaries of consecutive conv blocks |
| typed-parameter-buffers | memory-layout | Store parameters in per-type buffers (tunable, constant, discrete, caches) |
| vectorized-128bit-loads | memory-layout | float4 global<->tile copies only when last-axis bytes are a multiple of 16, address 16B-aligned and strides aligned (runtime check; compile-time with aligned=True) |
| vectorized-reduce-copy-unroll | memory-layout | 128-bit packed volatile loads + warp hunk unrolling: multi-source reduce and multi-destination copy in one loop |
| virtual-memory-reserve-grow | memory-layout | Reserve a large virtual address range, map physical memory on demand to grow |
| write-into-batch-slot | memory-layout | Workers write directly into their slot of the final batch array (no gather copy) |
| zero-alloc-array-wrap | memory-layout | Reinterpret a 1D state vector as a static-size PtrArray without allocation |
| activation-checkpoint-cpu-offload | memory-saving | Store checkpointed layer inputs to CPU non_blocking, bring back for recomputation in backward (unsloth style) |
| activation-checkpoint-primitive | memory-saving | checkpoint: drop forward intermediates and recompute in backward (memory-time tradeoff) |
| activation-compression | memory-saving | Compress stored activations (Gist), compress gradients before sync (DALL-E) |
| activation-offload-saved-tensor-hooks | memory-saving | Offload activations to CPU via saved_tensors_hooks, overlapping transfers on a separate stream |
| buffer-donation | memory-saving | donate_argnums reuses train-state and env-state buffers for outputs (no copies or double memory) |
| chunk-based-heterogeneous-placement | memory-saving | Group parameters into fixed-size chunks used as the unit of communication and movement |
| chunked-entropy-recompute | memory-saving | Compute logit entropy in [chunk, vocab] pieces; during training checkpoint and recompute only the entropy |
| cpu-offload-optimizer | memory-saving | In backward hooks, copy each parameter gradient D2H non_blocking to pinned memory on a side stream + record an event |
| dequant-scratch-buffer-reuse | memory-saving | Dequantize 4-bit weights into one global per-device buffer, overwritten each time |
| deterministic-address-host-offload | memory-saving | Keep Engram tables (addresses determined by input tokens only) in RDMA-registered host memory, background one-sided RDMA reads at forward start |
| dora-detached-norm-cache | memory-saving | Detach DoRA weight column norms from the gradient graph and cache them |
| ema-on-cpu-async | memory-saving | Keep parameter EMA in CPU memory, update asynchronously after each step (zero GPU memory and time) |
| expandable-segments-allocator | memory-saving | PYTORCH_CUDA_ALLOC_CONF=expandable_segments to limit fragmentation in long training runs |
| expert-specialized-finetuning | memory-saving | Collect expert routing stats (gate/token scores) on task samples, train only cumulative top_p experts |
| fixed-buffer-chunked-ep | memory-saving | Run EP dispatch/combine in chunks over a fixed-capacity symmetric buffer (memory independent of worst-case routing imbalance) |
| fp8-activation-storage-only | memory-saving | Compute in BF16, store backward activations only as FP8-E4M3 (1x128 tiles, FP32 scales) + offload remaining activations to CPU (copy engine) |
| fx-subgraph-sequential-calibration | memory-saving | Trace the model with torch.fx and split into subgraphs at sequential-target module boundaries |
| ghost-norm-per-example-clipping | memory-saving | custom_vjp computes only per-example gradient norms in backward (no per-example gradients), two-pass DP-SGD |
| grad-in-forward-inplace | memory-saving | Loss forward kernel writes gradients in place over the logit buffer; backward only scales by grad_output (skipped if 1.0) |
| inplace-broadcast-update | memory-saving | Update output struct fields with in-place fused broadcast (.=), no per-step allocation |
| inplace-depthwise-channel-buffer | memory-saving | Depthwise conv copies one channel at a time to a temp buffer, writes output over the input |
| interpolate-instead-of-store | memory-saving | Do not store the third sequence (x); reconstruct it by lerp of y and z so memory matches the base optimizer |
| layerwise-weight-offload-hook | memory-saving | AlignDevicesHook: load weights from weights_map (CPU/disk) to the execution device just before module forward, back to meta right after |
| lisa-random-layer-activation | memory-saving | LISA: every few steps enable requires_grad on n random layers only, limiting optimizer state and gradient memory to those layers |
| liveness-buffer-reuse | memory-saving | Sort tensor live intervals by size descending, assign each the lowest non-overlapping offset (greedy-by-size) |
| lora-low-rank-adapter | memory-saving | Freeze base weights, train only the low-rank adapter W + (alpha/r)·B·A |
| lowbit-int32-bitpack | memory-saving | Pack n-bit integer weights into int8/16/32/64 containers with mask, shift, OR |
| merge-adapter-for-inference | memory-saving | Merge adapters into base weights before inference: zero extra latency |
| min-cut-fusion-boundary-remat | memory-saving | Choose tensors passed from producer to consumer fusion by min cut (igraph), recompute the rest on the consumer side; matmul, reduction and RNG outputs always saved |
| mmap-weights-low-memory | memory-saving | mmap weights and KV cache so they spill to disk under memory pressure |
| next-obs-dedup-replay | memory-saving | optimize_memory_usage: reuse obs[(i+1)%N] instead of storing next_obs separately |
| oom-adaptive-microbatch | memory-saving | device_train_microbatch_size='auto' |
| optimizer-step-in-backward | memory-saving | Per-layer immediate update via register_post_accumulate_grad_hook (no gradient buffers) |
| paged-optimizer-unified-memory | memory-saving | Optimizer state in cudaMallocManaged unified memory, prefetched on demand |
| patch-based-inference | memory-saving | Run memory-heavy early stages per spatial patch (overlap by receptive field, recompute) |
| per-head-attention-chunking | memory-saving | Per-head attention chunked by 512 query tokens (SPLIT_EINSUM_V2), falls back to v1 when short |
| persistent-transient-allocation | memory-saving | Allocate transient arrays sized by arguments once per SDFG lifetime instead of per call (persistent); small arrays on stack |
| pipeline-output-pseudo-free | memory-saving | Free pipeline outputs sent downstream by shrinking .data to one element; call the C++ autograd engine directly to bypass shape checks |
| quantized-optimizer-state | memory-saving | Store Adam first/second moments as 8-bit/4-bit with blockwise scales + dynamic code map (qmap), or FP8 |
| readonly-model-view-for-offload | memory-saving | For models whose weights move to GPU/NPU, map the model file read-only to avoid copy-on-write committed memory |
| recompute-in-backward | memory-saving | Backward recomputes P=softmax(QK^T) from LSE instead of storing it; dQ accumulated atomically in an FP32 buffer then post-processed |
| remat-policy | memory-saving | jax.checkpoint policy selects save / recompute / CPU offload |
| remat-policy-autosearch | memory-saving | Binary-search per-tensor remat/offload/device settings with compiler memory estimates for the largest fitting batch with least recomputation |
| rematerialize-to-peak-memory | memory-saving | Clone forward fragments of a pipeline stage right before their backward users, recomputing instead of storing activations (optionally merged into consumers) |
| rollout-sleep-offload | memory-saving | In colocated mode, sleep the rollout engine during training and wake it for generation; transfer weights trainer->inference via a model update group |
| row-batched-dense-assembly | memory-saving | Compute the NxN influence matrix by row blocks (batch_size) via batch_function to cap intermediate tensor memory |
| save-rstd-recompute-norm | memory-saving | RMSNorm stores only a per-row inverse std scalar and recomputes normalized values in backward |
| scan-microbatch-accumulation | memory-saving | Reshape batch to (AccumStep, Microbatch) and accumulate with jax.lax.scan (fold) |
| selective-activation-recompute | memory-saving | Recompute only memory-heavy, low-FLOP parts like attention core (recompute-granularity selective), RNG state tracker replays dropout |
| selective-log-softmax-loop | memory-saving | Replace log_softmax->gather with a row loop + logsumexp to cut peak memory |
| sequential-layer-calibration-offload | memory-saving | Layer-by-layer calibration with layer input/output caches as disk-backed sequences (DiskBackedLayerOutputSequence), finished layers offloaded to disk |
| stateless-philox-rng-recompute | memory-saving | Stateless Philox uniform RNG taking (seed, offset): regenerate dropout masks in backward instead of storing them |
| static-memory-arena-planning | memory-saving | Minimize arena size with greedy first-fit interval placement by buffer lifetime, sizes descending |
| storage-folding-ring-buffer | memory-saving | Fold producer buffers to the consumer window size (modulo-indexed ring buffer) to stay cache-resident; round up to vector-width multiples for register allocation |
| weight-size-bisect-chunking | memory-saving | Bisect the graph by cumulative weight size into two models, with fp32 casts and output checks at the boundary |
| active-subspace-reduction | model-reduction | Find the active subspace by eigendecomposition of gradient covariance to reduce input dimension |
| analytical-first-denoise-step | model-reduction | Noisiest first step via scheduler formula without a network evaluation (eps ~ x_T) |
| differentiable-predictive-control | model-reduction | Train constrained MPC offline as policy net + differentiable model rollout + penalty loss (DPC) |
| dmd-linear-surrogate | model-reduction | Fit a DMD matrix (x' ~ A[x;u]) to sim data by pseudoinverse and use it as a linear surrogate |
| dyna-sparse-surrogate-env | model-reduction | Periodically refit SINDy dynamics and reward models on real env data, train the policy in the surrogate env (Dyna) |
| empirical-interpolation-restricted-op | model-reduction | Evaluate nonlinear operators only at EI-Greedy/DEIM interpolation points |
| encode-once-decode-many | model-reduction | Encode template images once into an object model, then run only the decoder per query |
| energy-truncation-rank | model-reduction | Choose truncation rank automatically by singular value residual ratio (r<1) or fixed count (r>=1) |
| fine-grained-shared-experts | model-reduction | Split experts finely to increase active combinations; isolate common knowledge in always-on shared experts |
| finite-state-inflow-rom | model-reduction | Replace wake computation with a finite-state dynamic inflow model (Huang-Peters), a few-state ODE |
| first-block-residual-cache | model-reduction | If the relative change of the first block residual between steps is below threshold, skip remaining blocks and add the cached residual |
| first-order-actuator-filter | model-reduction | Simplify actuators to a first-order filter: 0.9·previous + 0.1·command |
| hashed-ngram-embedding-lookup | model-reduction | Hash n-gram tokens with per-layer multipliers and XOR, mod a per-head prime, for embedding lookup: O(1) memory lookup instead of compute |
| hierarchical-approximate-pod | model-reduction | HAPOD: tree-partitioned snapshots for parallel, incremental POD compression |
| hypersolver-residual-correction | model-reduction | Small network learns and corrects the local error of a large-step integrator normalized by h^(p+1) (hypersolver) |
| inference-step-count-reduction | model-reduction | Train with 100 steps, infer with fewer num_inference_steps/timesteps or a different scheduler (DPM-Solver etc.) |
| intrinsic-modal-nonlinear-rom | model-reduction | Nonlinear ODE in intrinsic (velocity, strain) coordinates projected on linear FE (K,M) modes, precomputed quadratic coupling tensors |
| kpls-reduced-kriging | model-reduction | Reduce kriging hyperparameter dimension with KPLS (partial least squares) |
| krylov-moment-matching-rom | model-reduction | Arnoldi (one-sided, two-sided, rational, MIMO) moment-matching ROM at interpolation points, restart at r-1 if unstable |
| latent-space-generative-design | model-reduction | Compress shapes into a low-dim latent (auto-decoder) and run diffusion sampling there to cut design-space search cost |
| learned-pressure-operator | model-reduction | Replace the pressure Poisson solve with a neural operator (solver swappable at runtime) |
| learned-table-surrogate-mlp | model-reduction | Approximate aero coefficient lookup tables (~44) with a small ReLU MLP evaluated as batched GEMM |
| low-rank-squared-smith-balancing | model-reduction | Gramians via low-rank squared Smith iteration + SVD truncation, balanced truncation ROM |
| modal-substructure-reduction | model-reduction | Reduce DOFs with Guyan, Craig-Bampton and modal truncation |
| neural-surrogate-batch-eval | model-reduction | Batch evaluation of the NeuralFoil surrogate over (alpha, Re) |
| neural-surrogate-solver-replacement | model-reduction | Replace an expensive viscous panel solver (XFOIL) with a pure NumPy MLP surrogate (NeuralFoil) + Mahalanobis confidence gate |
| offline-grid-surrogate | model-reduction | Precompute expensive analyses on a grid and replace them with an interpolating surrogate |
| offline-online-projection | model-reduction | Project parameter-affine operators onto the basis offline; online does only small dense computations |
| pls-projected-kriging | model-reduction | KPLS: a few PLS components reduce correlation-length hyperparameters from d to n_comp |
| pod-interpolation-rom | model-reduction | Non-intrusive surrogate from snapshot POD + coefficient interpolation (RBF/GPR/ANN) |
| pod-observation-compression | model-reduction | Project high-dim sensor observations onto a few POD (SVD) modes (2 configured) as surrogate dynamics and policy input |
| pod-projected-assembly | model-reduction | Accumulate phi^T A directly by row-block batches in a POD basis (no full A stored), solve reduced phi^T A phi, recover mu=phi mu_r |
| polynomial-chaos-surrogate | model-reduction | PCE surrogate instead of expensive analysis: least-squares orthogonal polynomial fit, mean (0th coefficient), variance and Sobol indices from coefficients |
| precomputed-aic-linear-correction | model-reduction | Compute VLM aerodynamic influence matrix (AIC) once at init; sideslip added linearly from a ±1° finite-difference correction |
| pseudo-lidar-analytic | model-reduction | Pseudo-lidar fills angular bins with closeness values analytically from object positions instead of raycasts (default); real lidar (mj_ray) optional |
| quasi-steady-lowpass-rom | model-reduction | Replace unsteady dynamics with steady solution + first-order low-pass (exponential weighting) |
| reasoning-trace-distillation | model-reduction | SFT a small model on reasoning data from a large RL model: better than RL on the small model directly |
| region-atlas-lowrank-table | model-reduction | Partition domain by analytic boundaries, compress per-region tables with low-rank SVD (r=20) + per-mode cubic Hermite; singular patches use the original model |
| residual-riesz-error-estimate | model-reduction | Offline error estimate by projecting residuals onto a reduced space (ResidualReductor) |
| sparse-gp-inducing-points | model-reduction | Inducing-point (FITC/VFE) sparse GP: O(n^3) to O(n m^2) |
| sparse-policy-distillation | model-reduction | Distill a trained neural policy into a sparse polynomial policy (interpretable, cheap inference) |
| stepwise-term-selection | model-reduction | Reduce PCE terms with stepwise regression, backward elimination (alpha_out 0.15), best subset to curb overfitting and sample count |
| stochastic-reduced-order-model | model-reduction | Approximate distributions with a few weighted samples (SROM), minimizing moment, CDF and correlation error |
| surrogate-fidelity-ladder | model-reduction | Wind field models as a W0-W3 fidelity ladder, validated stage by stage |
| swappable-physics-fidelity | model-reduction | Swap physics backends (fast_physics, JSBSim, MATLAB, nonphysics, Unreal) in the same scene by config |
| symbolic-distillation-layer-replacement | model-reduction | Capture trained block I/O with forward hooks and find per-output-dimension formulas with PySR |
| symmetry-averaged-inference | model-reduction | Infer mirror-symmetric inputs together and average to enforce invariance structurally |
| system-id-from-flight-logs | model-reduction | Identify simplified dynamics coefficients by least squares on flight logs |
| variable-fidelity-switch | model-reduction | Switch the same model between quasi-steady (low fidelity) and unsteady rVPM (high fidelity) |
| viterna-post-stall-extrapolation | model-reduction | Extrapolate post-stall high angle-of-attack coefficients with the Viterna method |
| accelerator-core-binding | multi-device | Assign device lists and NPU core groups (NPU_ALL, NPU_0, NPU_01 ...) per model (engine) to spread models across cores |
| annotation-driven-spmd-partitioning | multi-device | GSPMD: compiler infers partitioning of all ops from a few tensor sharding annotations |
| cpu-gpu-hybrid-moe-offload | multi-device | MoE: hot experts and attention on GPU, rare experts in CPU memory computed on CPU; only activations cross PCIe, not weights |
| custom-allreduce-p2p | multi-device | All-reduce over NVLink P2P IPC buffers: one-shot for small messages, two-shot (reduce-scatter+all-gather) for large |
| device-auto-fallback | multi-device | One CUDA module: GPU if present, OpenMP CPU if absent or too old |
| hierarchical-allreduce | multi-device | Hierarchical all-reduce: intra-node reduce (NVLink/shared memory), inter-node all-reduce, intra-node broadcast |
| horovod-weak-scaling | multi-device | Horovod data parallel with weak scaling (collocation points split per rank) |
| lamport-flag-free-allreduce | multi-device | Fill receive buffers with -0.0 and poll the data itself until values are no longer -0 |
| logical-axis-sharding-rules | multi-device | Name tensor axes logically (batch, embed, mlp...) and map them to data/model mesh axes by priority rules |
| lpt-greedy-block-assignment | multi-device | Sort blocks by cost descending and assign to the least-loaded rank via heap (LPT); cost is 64B-aligned memory or a dimension polynomial |
| multi-nic-slice-striping | multi-device | Split large transfers into slice_size pieces across multiple topology-preferred HCAs, bucket per device and batch-post per QP watermark (max_wr*num_qp) |
| multi-plane-fat-tree | multi-device | Two-layer multi-plane fat tree (MPFT) with an independent network plane per GPU-NIC pair: cheaper scaling than three layers |
| multipath-packet-spraying | multi-device | Spray one flow across multiple QPs (paths) to avoid single-path congestion |
| per-step-fault-tolerant-quorum | multi-device | Reconfigure replica groups each step via quorum (lighthouse heartbeat), quorum computed asynchronously overlapped with forward |
| running-stats-delta-merge | multi-device | all_reduce only moment deltas since last merge for observation normalization stats across ranks (FP64 buffers) |
| sequence-sharded-linear-scan-correction | multi-device | Shard sequence across devices, scan each with h0=0, correct y afterwards with the previous shard's last h and cumulative product prod(a) |
| shared-memory-offset-array | multi-device | Intra-node shared-memory offset array |
| single-controller-async-dataflow | multi-device | Pathways: a single Python client gang-schedules thousands of accelerators via sharded async dataflow (futures) |
| slice-granularity-elastic-training | multi-device | When a slice dies, continue on remaining slices without job restart (tens of seconds to reconfigure), ~97% throughput during recovery |
| topology-aware-channel-search | multi-device | Search the PCIe/NVLink/NIC topology graph to pick ring/tree paths and channel count |
| topology-aware-device-mesh | multi-device | Factor model-parallel tiles (x,y,z,core) by physical topology, fill same-node cores first, keep host contiguity |
| topology-aware-rank-order | multi-device | Reorder ranks by physical topology (same block/rack) on GCP clusters so neighbor ranks communicate locally |
| weighted-prefix-partition | multi-device | Balanced partitioning by prefix sum of element weights (Exscan) |
| ensemble-acq-pareto-batch | multi-objective | Treat multiple acquisition functions as multi-objective and propose batches from the Pareto front |
| nsga2-dedup-front-cap | multi-objective | NSGA-II: deduplicate design vectors before sorting + cap first-front occupancy (default 0.5 N_pop) to prevent diversity collapse |
| nsga2-pareto | multi-objective | NSGA-II two-objective (mass, failure rate) Pareto search over a mixed-discrete architecture design space |
| tolerance-dominance-filter | multi-objective | Remove practically identical solutions via atol-based dominance and sorting |
| amortized-preconditioner-refresh | optimizer-design | Refresh expensive preconditioners (matrix inverse roots, eigendecomposition) only every N steps, grafting before start |
| aux-loss-free-bias-balancing | optimizer-design | Add per-expert bias to gate scores for top-k selection only, weights from original scores; bias -γ if overloaded, +γ if underloaded |
| blocked-preconditioner-max-dim | optimizer-design | Split large parameters into max_preconditioner_dim blocks and merge small dims (merge_small_dims) |
| cautious-update-mask | optimizer-design | Shrink components where update and gradient signs differ (Cautious); weight decay only on matching signs |
| cispo-clip-is-weight | optimizer-design | Clip importance-sampling weights (stop-grad) instead of token updates so every token contributes gradient |
| decoupled-weight-decay-matrix-optimizer | optimizer-design | Decoupled weight decay for orthogonalizing optimizers too (large-scale training stability) |
| factored-second-moment-adafactor | optimizer-design | Factor second moment into row and column vectors (above min_dim_size_to_factor), decay 0.8, scaled by parameter scale |
| global-batch-load-balance-loss | optimizer-design | MoE load-balance loss from global-batch statistics instead of micro-batch |
| gradient-lowrank-projection | optimizer-design | Project gradients onto top-r SVD singular vectors, keep optimizer state in the low-rank space, refresh subspace every update_proj_gap |
| gram-prescale-skip-iteration | optimizer-design | Prescale by Gram matrix row norms (AOL) and reuse that Gram in the first iteration: 5 iterations to 4 |
| grpo-group-baseline | optimizer-design | Sample G (64) answers per question, use group-normalized advantage (r-mean)/std, drop the critic |
| gspo-sequence-level-ratio | optimizer-design | Importance ratio as length-normalized sequence likelihood ratio, clipping at sequence level (range 3e-4/4e-4) |
| hybrid-optimizer-param-groups | optimizer-design | multi_transform/masked: different transforms per parameter label (matrices=Muon, rest=Adam) |
| lamb-large-batch-fewer-bubbles | optimizer-design | LAMB allows 4x batch, cutting pipeline bubbles 87.5% at the same PP |
| learning-rate-grafting | optimizer-design | Direction from Shampoo, magnitude (norm) grafted from Adam/SGD update |
| loraplus-separate-lr | optimizer-design | LoRA+: B matrix (and 1D params) get lr_ratio times larger learning rate than A |
| multi-token-prediction | optimizer-design | Sequential MTP modules after the main model (depth D=1, shared embedding/output head) predict further tokens for denser training signal; reused as speculative decoding drafts |
| newton-schulz-orthogonalized-update | optimizer-design | Orthogonalize momentum of 2D weights with Newton-Schulz/Polar Express polynomial iterations (Muon->ANVIL) |
| online-weight-averaging | optimizer-design | Maintain poly (1/t family) and EMA weight averages as separate state_dicts during training |
| qk-clip-per-head | optimizer-design | MuonClip: if a head's max attention logit exceeds τ=100, rescale its Wq and Wk by γ=min(1,τ/Smax) |
| risk-seeking-elite-policy-gradient | optimizer-design | Policy gradient on only the top risk_factor quantile of the batch (risk-seeking PG) |
| rl-keep-routing-and-sampling-mask | optimizer-design | MoE RL: reuse expert routes and top-p/top-k masks from sampling in the training forward |
| rslora-rank-stable-scaling | optimizer-design | Rank-stabilized scaling alpha/sqrt(r) |
| schedule-free-averaging | optimizer-design | Interpolation and weighted iterate averaging instead of an LR schedule (Schedule-Free): no need to know the final step |
| sign-momentum-update | optimizer-design | Sign updates: equal magnitude per component, optimizer state is one momentum |
| submatrix-selection-error-feedback | optimizer-design | Orthogonalize and communicate only the top-α fraction of rows by norm, accumulate the rest via error feedback (Dion2) |
| symmetric-ppo-clip | optimizer-design | Symmetric PPO clip lower bound 1/(1+ε) instead of 1-ε (log space) |
| unit-norm-weight-projection | optimizer-design | FlashSAC: after each optimizer step reproject linear layer rows to unit norm and norm layer weights to sqrt(d) |
| update-rms-shape-scaling | optimizer-design | scale_by_shape: width transfer (sqrt(out/in)) or RMS matching (0.2·sqrt(max)) scaling |
| zero-init-readout | optimizer-design | Zero-initialize readout layer and query |
| case-sharded-eval | parallelism-data | Split eval cases by (rank, world_size), run, merge result dicts |
| cpu-side-allreduce-hfreduce | parallelism-data | On PCIe A100 clusters: gradients D2H (GDRCopy), intra-node reduction with CPU SIMD, inter-node allreduce over IB |
| diloco-outer-nesterov-sync | parallelism-data | DiLoCo: several inner steps per replica, then sync via outer Nesterov SGD (less frequent DCN communication) |
| ensemble-vmap-training | parallelism-data | Compute losses and gradients of an N-model ensemble at once with one filter_vmap |
| pmap-pmean-data-parallel | parallelism-data | Split envs and batches per device, average gradients and KL with lax.pmean |
| ragged-block-sharding | parallelism-data | RaggedShard: asymmetric element/row/block sharding with per-device ratios (local_units) and prefix dims over contiguous memory |
| ring-allreduce-bandwidth-optimal | parallelism-data | Ring all-reduce (reduce-scatter + all-gather) sends only 2(n-1)/n bytes regardless of rank count |
| round-robin-param-compute-allgather | parallelism-data | Layer-wise distributed optimizer: layers split across DP ranks, full-matrix update, then all_gatherv |
| tsqr-tree-reduction | parallelism-data | TSQR of a row-distributed tall matrix (local QR, log2(P)-level tree merge of R blocks), then small nxn SVD for POD |
| zero-redundancy-optimizer | parallelism-data | FSDP2 (fully_shard, DTensor shards) per-block wrapping + MixedPrecisionPolicy (param bf16) |
| zeropp-quantized-hierarchical | parallelism-data | ZeRO++: block-quantized all-gather, intra-node weight replica remapping (hpZ), all-to-all quantized gradient averaging |
| adaptive-moe-parallelism-switch | parallelism-model | Layout that lets adaptive_r switch DP/EP/MP combos each iteration with no weight relocation cost |
| attention-dp-moe-ep | parallelism-model | Attention and shared experts in DP, routed experts in cross-node EP (prefill EP32, decode EP144) for larger per-expert batches |
| attention-ffn-disaggregation | parallelism-model | Disaggregate attention and FFN (MoE) onto different GPU groups, hide RDMA round trips with a 3-stage micro-batch pipeline |
| bidirectional-pipeline-overlap | parallelism-model | Feed micro-batches from both ends so one rank runs forward and backward chunks together (overlapped_forward_backward), overlapping compute and communication |
| comm-roofline-parallelism-choice | parallelism-model | Choose DP/FSDP/TP/EP extents quantitatively from collective cost formulas (AllGather/ReduceScatter ~ B/W, AllReduce 2x) |
| context-parallelism | parallelism-model | Context parallelism (CP): split the sequence axis across GPUs and exchange KV ring-attention style |
| cp-allgather-kv | parallelism-model | Context parallelism via K/V all-gather instead of ring, sequence split into 2xCP chunks for causal mask load balance (small K/V under GQA) |
| cp-causal-load-balance-pad | parallelism-model | Under context parallelism pad sequences to multiples of cp·2·tp and pair front/back chunks to balance causal attention work |
| expert-parallel-all-to-all | parallelism-model | Permute MoE tokens by expert, dispatch/combine via all-to-all (or DeepEP/HybridEP), fused permute overlapped with shared experts |
| expert-tensor-parallel-decoupled | parallelism-model | Separate TP degree for MoE experts (ETP) decoupling attention TP from expert parallelism |
| factor-based-sharding-rule | parallelism-model | Express dims per op as shared factors (compound factors for reshape) so one rule, same factor same axis, propagates through all ops |
| interleaved-1f1b-pipeline | parallelism-model | PipelineEngine AllForwardAllBackward / OneForwardOneBackward engines |
| lasp-plus-allgather-kv-state | parallelism-model | Replace the serial send-recv chain of linear-attention sequence parallelism with local KV state computation + AllGather |
| moe-parallel-folding | parallelism-model | Parallel Folding: different parallel configs for attention and MoE layers (e.g. attention TP4, MoE ETP1 with large EP) |
| node-limited-group-routing | parallelism-model | Group experts by node, keep top topk_groups groups by group score (sum of top 2), then top-k within them |
| parallelism-dim-ordering-bandwidth | parallelism-model | 4D parallel order [TP, CP, PP, DP(FSDP)]: most bandwidth-hungry axis innermost (intra-server NVLink) |
| pipeline-schedule-control-deps | parallelism-model | Add must-run-before control deps between pipeline fragments and topologically sort to implement 1F1B etc., then remove the deps |
| pp-stage-layer-balancing | parallelism-model | Remove one transformer layer from first and last PP stages to balance embedding/output memory and compute; micro-batch count N independent of stage count |
| redundant-expert-replication | parallelism-model | Repeatedly replicate the heaviest logical experts by load stats (minimize max load per replica) to fill physical expert slots |
| ring-attention-sequence-parallel | parallelism-model | Zigzag ring attention: each rank holds a front and back half block to balance causal load |
| rollout-dp-over-tp | parallelism-model | Rollout: lower TP, more replicas (DP) for throughput, gpu_memory_utilization 0.5-0.7 |
| sequence-parallelism | parallelism-model | Split TP all-reduce into reduce-scatter + all-gather, sharding LayerNorm/dropout activations along the sequence axis |
| sharding-propagation-priority | parallelism-model | Sharding propagation in nested loop levels (user priority iterations, then op priority with elementwise/reshape first) |
| shift-buffer-spmd-pipeline | parallelism-model | PP as one SPMD loop: stage-dim state buffer sharded on a mesh axis, shifted right by one each iteration (jnp.pad) + where to inject input |
| tensor-parallel-newton-schulz | parallelism-model | Orthogonalize tensor-parallel sharded matrices: distributed Frobenius norm all_reduce, duplicated/distributed modes |
| tensor-parallelism | parallelism-model | Split Linear weights by column/row (Column/RowParallelLinear) so MLP and attention blocks need one all-reduce across GPUs |
| ulysses-a2a-sequence-parallel | parallelism-model | Ulysses sequence parallel: all-to-all on q/k/v switches sequence sharding to head sharding, then local attention |
| vocab-parallel-cross-entropy | parallelism-model | CE on vocab-sharded TP logits: all-reduce only max, sum and target logit, no full logit gather |
| async-checkpoint-writer | postprocessing-reduction | Thread-pool async checkpoint writes + max_concurrent_gb cap on concurrently written shards (prevents host memory blowup) |
| async-metrics-bookkeeping | postprocessing-reduction | Accumulate metrics as GPU tensors, collect every metrics_collect_interval |
| atomic-checkpoint-write | postprocessing-reduction | Write checkpoints to a temp file and swap with os.replace, keep only the latest N |
| background-lz4-stream-compression | postprocessing-reduction | Collector thread LZ4-stream-compresses fixed frames and sends them (decoupled from calling thread) |
| c-extension-io-parser | postprocessing-reduction | C extension for large CSV and triangulation (.tri) reads: count rows first, allocate NumPy arrays once, fill per column |
| case-property-cache | postprocessing-reduction | Memoize per-case state of the run matrix (iteration count, done flag) in CaseCache to avoid reparsing files across thousands of cases |
| chunked-vocab-logsumexp | postprocessing-reduction | Two-stage softmax_with_temperature over large vocab: per-chunk (sum, max) then re-reduce |
| compute-io-overlap-async | postprocessing-reduction | Launch GPU compute asynchronously while the host writes the previous result to disk (hide output post-processing behind compute) |
| decimated-output-io | postprocessing-reduction | Save VTK every nsteps_save, restart files every nsteps_restart |
| device-callback-logging | postprocessing-reduction | Inside jit loops send only metrics to host asynchronously via jax.debug.callback |
| eval-generation-length-cap | postprocessing-reduction | Cap eval generation length at min(max_length, max_new_tokens) |
| fuse-small-pre-post-ops | postprocessing-reduction | Fuse Q-norm, Q-RoPE, attention, O-RoPE (conjugate) and FP8 cast into one kernel, removing small pre/post kernels |
| gpu-batched-rendering | postprocessing-reduction | Render all env cameras at once with GPU batched rendering (SAPIEN raster), poses linked by GPU indices |
| gumbel-max-fused-sampling | postprocessing-reduction | Temperature, min-P and categorical sampling in one pass over logits without softmax |
| headless-training-mode | postprocessing-reduction | headless=True makes plotting, windows, input handling and render/save helpers all no-ops |
| incremental-kmp-stream-parse | postprocessing-reduction | Match delimiters in streaming output across chunk boundaries with incremental KMP, buffer incomplete UTF-8; no rescans |
| lazy-postprocessing-results | postprocessing-reduction | Store only state during sim; compute and cache output/event results on access (LazySimResult) |
| masked-episode-stats | postprocessing-reduction | Accumulate episode return and length on device with done multiplicative masks (stats without Python callbacks) |
| multi-tier-emergency-checkpoint | postprocessing-reduction | Separate frequent local (host RAM, local disk) checkpoints from rare persistent ones; recover from replicas on other slices on failure |
| output-variable-subset | postprocessing-reduction | track option ('all'/'default'/'none'/field tuple) selects recorded state to shrink history arrays |
| packed-bitmask-logit-mask-kernel | postprocessing-reduction | Apply 32-bit packed bitmasks to logits in place: 128-bit groups per thread, skip all-allowed groups, write one -inf group for all-forbidden without reading |
| persisted-per-stage-state-cache | postprocessing-reduction | Store per-feature results/state in the design file to skip timeline re-evaluation on open; shared bodies saved once, thin state when large |
| persistent-output-buffers | postprocessing-reduction | Commit measurements to persistent contiguous output buffers so returned tensor addresses stay fixed across steps and resets; partial resets update only reset envs |
| pipeline-process-split-tokenize-detokenize | postprocessing-reduction | Split tokenization (HTTP server), scheduling (router), inference and detokenization into separate processes to overlap pre/post-processing with inference without GIL contention |
| postprocess-in-graph | postprocessing-reduction | Put box xywh->xyxy conversion, class argmax and score multiply inside the model graph to run on the accelerator with smaller outputs |
| replica-parallel-save | postprocessing-reduction | Slice a shard replicated across devices along a divisible axis by replica count so each replica moves only one piece to host for saving |
| sampled-periodic-eval-set | postprocessing-reduction | Periodic eval by step interval not wall time, on an unbiased sample instead of the full set; eval batch >= train batch (no stored activations) |
| separate-eval-job-from-checkpoints | postprocessing-reduction | Eval inside the training job (EveryNSteps) or as a separate job (StandaloneEveryCheckpoint: on every new checkpoint) |
| sequential-loop-cpu-fallback | postprocessing-reduction | Recursive (y[t] depends on y[t-1]) prediction is small vector ops dominated by GPU launch overhead: move inputs to CPU once, run in NumPy, return only results |
| single-consumer-history-queue | postprocessing-reduction | Push run history entries into an unbounded queue; one consumer thread handles plugin and file writes |
| single-step-history-storage | postprocessing-reduction | Drop intermediate SMC generation records, keep only the last generation in memory |
| sorting-free-sampling | postprocessing-reduction | Sort-free top-K/top-P sampling: inverse-CDF sample from uniform RNG, then reject/retry with two-pivot bisection (block scan and reduction) |
| step-continuation-skip-stage | postprocessing-reduction | In persistent batch, reuse mjSTAGE_VEL computed for observations as the first half of the next step (continue via mj_step2), only when results match a full step |
| throttled-solver-callback-strict-fail | postprocessing-reduction | Iteration callback only counts iterations with throttled display; raise non-finite, non-converged and breakdown as exceptions at the end |
| tiered-result-archiving | postprocessing-reduction | Tiered retention: clean (some files like restarts) / archive (tar groups or folders, delete originals) / skeleton (keep minimum) |
| time-and-step-checkpoint-policy | postprocessing-reduction | Temporary checkpoints at a min time interval (save_interval) plus step-policy permanent checkpoints; delete old temporaries |
| version-stamped-derived-cache | postprocessing-reduction | Cache derived property values on the object keyed by (owner, data, version); bump a global property version on sub-property change, recompute on mismatch |
| worker-columnar-transfer | postprocessing-reduction | Parse logs in a worker thread, return per-field Float64Array columns via transfer (zero copy) |
| zero-copy-serialization | postprocessing-reduction | Serialize most tensors as raw bytes (memoryview) without pickle |
| amp-dtype-per-device | precision | Low-precision LayerNorm: disable autocast, cast input to bf16/fp16 and run LayerNorm (same throughput as fused kernel) |
| amp-gradscaler-optional | precision | Optional AMP (autocast + GradScaler), unscale before clipping using scaler state |
| bf16-obs-storage | precision | Store observations as bf16 (truncate upper 16 bits), converting 8 at a time with AVX2 |
| compensated-state-accumulation | precision | madder: Kahan-compensated multiply-add (error term e accumulated separately), NEON badder variant |
| deviation-storage-fp32 | precision | Store values as deviations from a reference to keep FP32 significant digits (f_q - w_q, T - T0) |
| eigenvalue-shift-regularization | precision | For rank-deficient matrices shift by the min eigenvalue then add epsilon before inverse roots (avoid epsilon absorbed by large eigenvalues) |
| eigh-fp64-fallback | precision | Retry eigh in fp64 only on failure |
| estrin-polynomial | precision | Evaluate high-degree polynomials with Estrin's scheme (power-of-two subtrees) instead of Horner to shorten FMA dependency chains |
| exp2-polynomial-emulation | precision | FA4: compute part of exp2 with FMA polynomials instead of MUFU to spread the SFU bottleneck (ex2_emu_freq) |
| exp2-softmax-decomposition | precision | Decompose softmax into max subtract, x/ln2, exp2, multiply by reciprocal sum (matching accelerator primitives) |
| fast-math-module-option | precision | Per-module fast_math, max_unroll and mode (release/debug) options |
| fixed-point-bfp-math | precision | int32 fixed-point (BFP) arithmetic with per-quantity fractional bits (FRAC) |
| fp32-grad-reduce | precision | Gradient accumulation across micro-batches and FSDP reduce-scatter in FP32 |
| fp32-lm-head-rl-precision | precision | Fix train/inference token probability mismatch in RL with an FP32 LM head |
| fp64-accumulator-fp32-terms | precision | Terms in float32, only atomic accumulators in float64: run-to-run gradient spread 5.1e-6 to 1.5e-14, removing IPOPT line-search stalls |
| fused-broadcast-muladd | precision | @muladd + @.. fused broadcast: stage updates in one loop with FMA |
| halving-add-fast-aggregation | precision | fast-aggregation: tree-sum int8 partial sums with vrhaddq_s8 (rounding halving add), accumulating without widening |
| log-sum-exp-weights | precision | Log-domain weights with log-sum-exp |
| matmul-precision-scoped | precision | Scoped fp32 matmul precision per op: highest for eigenvalue-sensitive ops, high (TF32) for accumulation, bf16 for Newton-Schulz |
| ozaki-int8-fp64-emulation | precision | Ozaki-I: align FP64 matrix row/column exponents, split into INT8 slices, multiply on INT8 tensor cores, reconstruct FP64 with error-free transforms |
| pairwise-chunked-accumulation | precision | Push per-CHUNK partial sums along k on a stack and merge ruler-function (bsr(step & -step)) times: binary tree summation, O(log k) error |
| polyfit-approx-function | precision | Codegen expensive functions as piecewise polynomial approximations |
| power-of-two-scale-bit-trick | precision | FP8 scales as powers of two (UE8M0): ceil log2 via exponent-bit extraction + nonzero mantissa check, 2^n via reinterpreting (n+127)<<23 |
| quaternion-norm-control | precision | Normalization control term c_q for integrating non-unit quaternions |
| reciprocal-newton-raphson | precision | vrcp14pd approximate reciprocal + one FMA Newton-Raphson step: division only as precise as needed |
| scaled-eps-jitter | precision | Always add (10+n)·eps diagonal jitter to stabilize Cholesky |
| square-root-qr-covariance | precision | Sum and condition covariances via square-root factor QR instead of direct addition (numerically stable) |
| switchable-matrix-precision | precision | Global FP64/FP32 switch for dense matrix precision (sgetrf saves memory and time) |
| ulp-accuracy-tiers | precision | Same function in accuracy tiers: xsinf_u1 (1.0 ULP, double-float arithmetic) / xsinf |
| adaptive-token-mask-cache | preprocessing-reduction | At grammar compile time precompute context-independent accepted/rejected tokens per parser state (store smaller side or bitset); at decode check only context-dependent uncertain tokens |
| aligned-binary-tensor-format | preprocessing-reduction | Store binary tensor chunks aligned to 64B multiples (tenbin), usable directly via mmap/RDMA without decoding |
| alternating-flip-augmentation | preprocessing-reduction | Instead of random flips: random on first epoch, then flip everything on odd epochs (alternating flip) |
| cache-deterministic-prefix-offline | preprocessing-reduction | Put a placeholder in the preprocessing pipeline; cache deterministic stages before it offline, run stochastic augmentation after it during training |
| cheap-feasibility-precheck | preprocessing-reduction | Before external aero analysis (XFOIL/MSES) reject invalid shapes via self-intersection, min curvature radius, max thickness, local thickness, min area and containment checks |
| compiled-index-builder | preprocessing-reduction | Build document-to-sample index (build_sample_idx) and dataset blend indices in pybind C++, cache as .npy |
| content-hash-solve-cache | preprocessing-reduction | Store expensive results (code cell execution, Sass compile, notebook filters) with an input content hash; reuse on hash match |
| convert-once-columnar-cache | preprocessing-reduction | Convert sources (CSV, Excel) to Parquet once, skip if present, compress with lz4 (speed) or zstd (size) |
| dataloader-init-fast-path | preprocessing-reduction | Prebuild index caches on a shared path; fast_cache_load skips file existence checks and cross-rank barriers |
| disable-gc-during-import | preprocessing-reduction | Disable gc during top-level imports (saves minutes of startup with side-effect-heavy imports like SeqIO) |
| distill-io-cache | preprocessing-reduction | Re-calling distill with the same input and parameters reuses saved I/O numpy arrays, skipping block re-execution |
| fixed-k-heap-observation | preprocessing-reduction | Pick only the K nearest road elements with a size-K max heap (no sort) for fixed-size observations, zero-padded if short |
| fp8-weight-cast-cache-microbatch | preprocessing-reduction | During gradient accumulation quantize weights to FP8 only on the first micro-batch, reuse the cache afterwards (is_first_microbatch) |
| full-batch-no-dataloader | preprocessing-reduction | Without minibatches prebuild the whole dataset as one batch reused every epoch (split per rank when distributed) |
| gpu-offload-preprocessing | preprocessing-reduction | Move image decode, resize, crop, normalize and augmentation from CPU to GPU operators (mixed-backend decoder) |
| gpu-resident-dataset-augmentation | preprocessing-reduction | Load the whole dataset to GPU as uint8; flips, translations and cutout as batched tensor mask ops (no DataLoader or CPU workers) |
| gpudirect-storage-read | preprocessing-reduction | cuFile (GPUDirect Storage) DMAs files straight to GPU memory without CPU bounce; pinned bounce buffer compat mode when unsupported |
| greedy-knapsack-packing-bisect | preprocessing-reduction | Greedy knapsack packing in preprocessing: sort by length, bisect for the longest sample fitting the remaining capacity |
| input-pipeline-profile-checklist | preprocessing-reduction | Input bottleneck checklist: non-colocated data IO, expensive online preprocessing (make it one-time offline), metric syncs as hidden barriers blocking prefetch, drop unused features early |
| jit-compiled-data-pipeline | preprocessing-reduction | Compile preprocessing ops with Numba njit (nogil=True, fastmath, parallel prange) and run per batch in GIL-free threads |
| lookup-table-normalize | preprocessing-reduction | uint8 pixel normalization and dtype conversion with one 256 x channel lookup table access (CPU njit / GPU ElementwiseKernel) |
| narrow-dtype-h2d-widen-on-gpu | preprocessing-reduction | Send input_ids as a narrow integer type and widen to int64 on GPU: less PCIe traffic |
| offline-pretokenize-shuffle-shards | preprocessing-reduction | Finish tokenization, shuffling and fixed-length packing with Ray before training, store as tar shards; training loop only reads |
| offline-sequence-packing | preprocessing-reduction | Pack each group of 1000 into fixed-length bins with binpacking.to_constant_volume, packing parallelized over worker processes |
| on-gpu-data-generation | preprocessing-reduction | Generate training samples (PDE solutions) on the fly on GPU with Warp kernels: no disk I/O or CPU preprocessing |
| operator-fusion-map-chain | preprocessing-reduction | Fuse consecutive compatible map operators into one task, removing intermediate block serialization and object store round trips |
| per-stage-concurrency-pipeline | preprocessing-reduction | Threaded async pipeline with per-stage concurrency instead of each worker process running the full pipeline; batching at the end |
| precompiled-binary-thermo-db | preprocessing-reduction | Precompile 2000+ species ASCII thermo/transport property inputs (thermo.inp) into a binary database |
| precompute-once-augment-cache | preprocessing-reduction | Compute normalization, flips and reflect padding once in the first epoch and cache; later epochs only crop |
| precomputed-teacher-cache | preprocessing-reduction | Compute target (teacher) hidden states/outputs for draft (student) training offline once, store as shards + index (mmap): no teacher forward in the training step |
| prefix-bit-bucket-shuffle | preprocessing-reduction | Split sorting into a key-prefix-bit bucket shuffle then in-partition sort (no global comparisons) |
| pregenerated-task-bank | preprocessing-reduction | Pregenerate millions of tasks stored compressed; sample by device array indexing during training |
| preprocess-normalize-in-model | preprocessing-reduction | Declare the calibration/inference preprocessing chain (resize, div 255, BGR2RGB, transpose, expandDim) in the compile config |
| preprocess-two-stage-index | preprocessing-reduction | Stage 1 (SIMD) only indexes structural character positions, stage 2 parses following the index; ondemand lazily parses only needed fields |
| preprocessing-result-cache | preprocessing-reduction | @tensor_cache reuses chunk index/offset preprocessing for the same cu_seqlens (no per-layer recomputation) |
| pretokenized-memmap-dataset | preprocessing-reduction | MMapIndexedDataset: .bin tokens + .idx offsets via np.memmap |
| proxy-model-hard-example-selection | preprocessing-reduction | Small proxy model selects the top half of batch losses for large-model training (proxy backprops only 1 in 4 steps) |
| regex-validated-bulk-numeric-parse | preprocessing-reduction | Validate numeric blocks with a regex, then bulk-convert with np.fromstring/np.frombuffer |
| scan-over-classes-mask-composite | preprocessing-reduction | Pixel rendering composites (index == k) mask x texture per block type, accumulated with lax.scan |
| segment-parallel-tokenization | preprocessing-reduction | Record special-token byte spans and encode plain-text spans in between in parallel with encode_batch_fast using a tokenizer without added vocab |
| sequence-packing-fixed-shape | preprocessing-reduction | Concatenate documents and cut into fixed-length chunks: same shape every step (no padding mask) |
| shard-to-learner-in-actor | preprocessing-reduction | Actor threads split trajectories by learner device count and finish device_put_sharded before handoff (zero learner preprocessing) |
| shared-prep-once-broadcast | preprocessing-reduction | Compute preprocessing shared by all faces (edge sampling, size field, seeding) once and broadcast |
| shm-ipc-zero-copy | preprocessing-reduction | Multiprocess workers write result arrays to shared memory and pass only names through the queue (no pickle copies) |
| streaming-cache-quick-start | preprocessing-reduction | Write tokenized output to a TensorStore (Zarr) columnar cache (data+offsets JaggedArray) while reading it, so training starts during cache build |
| topk-filter-observation | preprocessing-reduction | After distance computation keep only the K nearest road points via lax.top_k (invalid points set to inf) |
| versioned-table-cache | preprocessing-reduction | Disk-cache generated tables as msgpack+zlib, regenerate automatically on resolution change |
| vocab-as-hot-cache | preprocessing-reduction | Use vocabulary table lookup itself as the cache instead of an LRU (RwLock) BPE cache: return immediately if a piece is a whole token |
| active-set-species-pruning | problem-structure | Remove trace species with mole fraction below threshold (-log tolMoles) during iteration to shrink the matrix |
| acv-multifidelity-allocation | problem-structure | Approximate control variates (ACV), MLMC, MFMC: allocate high/low-fidelity sample counts by model cost and covariance to minimize variance under budget |
| agglomerated-multipole-interaction | problem-structure | Descend a grid agglomeration hierarchy, computing far-enough loops at one coarse level (AGMP) |
| algebraic-invariant-instead-of-search | problem-structure | Go liberty (atari) check via pseudo-liberty count, index sum and index-square sum invariants instead of BFS |
| analytic-sparse-partials | problem-structure | Predeclare sparse partial derivative patterns (rows/cols) + remove duplicate indices |
| biobjective-sorted-sweep | problem-structure | Two objectives: lexicographic sort, then sweep the running min of the second objective to assign fronts |
| block-triangular-decomposition | problem-structure | Dulmage-Mendelsohn block triangularization splits equation systems into strongly connected components solved sequentially from small blocks |
| cholesky-gls-likelihood | problem-structure | One Cholesky of the correlation matrix + triangular solves and economy QR for concentrated likelihood, with condition number check |
| compact-basis-design-space | problem-structure | Reduce design space dimension to weighted sums of a few baseline shapes chosen by forward search |
| compliance-regularization | problem-structure | Replace rigid constraints (massless rods) with stiff compliance to avoid DAE singularity |
| compute-where-active | problem-structure | Place compute elements (Lagrangian particles) only where vorticity exists |
| constant-kkt-prefactor | problem-structure | If the KKT matrix is independent of design variables invert once at setup; inner problem solved by one matvec (zero Newton iterations) |
| decoupled-two-stage-trim | problem-structure | Decompose trim into 2x2 CppAD Newton on longitudinal forces/moments (stage 1) and 1D thrust bisection (stage 2) |
| dependency-tracked-cache | problem-structure | out_of_date flag and serial number per result; upstream changes invalidate only downstream (lazy recompute) |
| discrete-kernel-transform | problem-structure | Round and one-hot transform integer/categorical variables inside the kernel |
| equation-oriented-simultaneous-solve | problem-structure | Solve all equations simultaneously instead of nested iteration |
| error-indicator-adaptive-refinement | problem-structure | Select refinement targets by flow indicator x cell length (V^(1/3)): compute only where needed |
| exact-hessian-injection-qp | problem-structure | For quadratic objective with linear constraints inject Lagrangian Hessian = 2W directly: one Newton step to converge without AD sweeps |
| explicit-equality-flags | problem-structure | Pass per-constraint equality flags to the solver to aid structure detection |
| goal-oriented-adjoint-adaptation | problem-structure | Adjoint-based goal-oriented mesh adaptation (refine only where output error originates) |
| grammar-prior-action-masking | problem-structure | Apply physical unit, length, nesting and relation priors as action probability masks to block invalid candidates |
| greedy-balanced-bin-packing | problem-structure | Fixed-count greedy packing (LPT): sort by weight descending, put into the lightest pack with room; groups to nodes, replicas to GPUs |
| hard-constraint-reparam | problem-structure | Satisfy initial/boundary conditions exactly by output reparameterization (u0 + (1-e^{-(t-t0)})·N), removing condition losses |
| hierarchical-x-correction-imputation | problem-structure | Correct hierarchical design vectors to valid values and impute inactive variables to remove duplicate evaluations |
| hoist-geometry-invariant-aic | problem-structure | With fixed geometry compute the influence matrix (AIC) once across conditions; only the RHS matvec per condition |
| imputation-ratio-encoding-metric | problem-structure | Score encoding quality by design-vector imputation ratio and distance correlation |
| incremental-distance-update | problem-structure | Incrementally update the distance matrix from changed coordinates only in local search |
| integer-epsilon-strict-bound | problem-structure | Turn strict inequalities on integer objectives into ε=1, upper bound at nadir+1 |
| kinematic-tree-sparsity | problem-structure | Exploit kinematic tree sparsity (parent array, subtree sizes) to cut inertia matrix factorization and product cost |
| kronecker-ssm-factorisation | problem-structure | Factor state-space covariance as isotropic (scalar x shared matrix), blockdiag (per-dim blocks via vmap) or matfree |
| ks-constraint-aggregation | problem-structure | Aggregate many constraints with an overflow-safe Kreisselmeier-Steinhauser smooth max |
| large-island-split-batching | problem-structure | Split large island constraints into splits (colors) that share no bodies |
| linear-constraint-separation | problem-structure | Move linear constraints out of the user function as a constant Jacobian |
| linear-problem-matrix-operator | problem-structure | For linear PDEs preassemble du/dt=Au+b as a MatrixOperator (no RHS function calls) |
| mass-splitting-reference-count | problem-structure | Count active slabs per body via bitmap popc and split mass (Jacobi-style averaging) for parallel updates |
| min-discrete-dt-as-max-step | problem-structure | Use the min dt of discrete subsystems as max_step of the continuous integrator |
| minimum-snap-linear-solve | problem-structure | Gather piecewise-polynomial (8-coefficient) boundary conditions into one linear system A c = b and solve by least squares |
| minvo-hull-spline-constraints | problem-structure | Convert B-spline control points to the MINVO basis so velocity and acceleration constraints become a few convex-hull vertices |
| mirror-symmetry-panel-halving | problem-structure | X-Z plane mirror symmetry (symmetric=True) halves panel count for longitudinal analysis: 4x cheaper AIC assembly, 8x cheaper LU |
| multifidelity-sample-allocation | problem-structure | Optimally allocate samples per fidelity from model cost and correlation (MFMC closed form) |
| num-nodes-diagonal-partials | problem-structure | Vectorize ODE components over a num_nodes axis and declare partials as diagonal sparse rows=cols=arange(nn) |
| partition-of-unity-localization | problem-structure | Split global RBF interpolation into overlapping local clusters (partition of unity) and blend with weights |
| patch-whitening-init | problem-structure | Initialize the first conv from the eigendecomposition of training-patch covariance (±eigvec/√λ) and freeze it |
| per-island-parallel-solve | problem-structure | Find contact-connected islands and dispatch per-island constraint solves to a thread pool |
| pseudospectral-mission-discretization | problem-structure | Turn the whole interval into algebraic equations with Chebyshev differentiation and integration matrices |
| qr-reorthonormalized-lyapunov | problem-structure | Re-orthonormalize the tangent space by QR every step and accumulate log of R diagonal (Lyapunov spectrum) |
| recovery-traffic-spread-chain-placement | problem-structure | Build chain tables as a balanced incomplete block design (BIBD) so a failed SSD's read traffic spreads 1/(n-1) over all others (solved by integer programming) |
| reduced-element-space-newton | problem-structure | Eliminate gas species variables analytically to shrink the Newton linear system below species count |
| replicate-global-parameter-per-stage | problem-structure | Replicate a global variable (final time T) per stage and tie with T_{k+1}=T_k equalities |
| run-length-dedup-compute | problem-structure | Compute once per run when the same field point repeats in long runs, then expand (4096+ rays, mean run 64+) |
| scc-block-nonlinear-solve | problem-structure | Split a nonlinear system into strongly connected component (SCC) blocks and solve sequentially |
| semilinear-split-codegen | problem-structure | Decompose RHS into linear A·x + quadratic xᵀBx + remainder C and feed IMEX/splitting integrators |
| separable-fft-tridiagonal-poisson | problem-structure | Directly solve a separable Poisson operator with horizontal FFT + vertical tridiagonal (Thomas, lax.scan) |
| separable-lowrank-covariance | problem-structure | Linear-time CMA with diagonal (sep-CMA) or low-rank (VD/VkD) covariance |
| sequential-variable-split | problem-structure | Choose between random trial sample locations with sequential weight optimization vs joint optimization |
| smooth-surrogate-functions | problem-structure | Smooth max/min/abs with hardness-controlled softmax-like functions |
| sparse-jacobian-wrt | problem-structure | Assemble Jacobians from per-constraint dependent variables (wrt) and a fixed sparsity pattern |
| sparse-partials-kron | problem-structure | Declare the constant sparse defect Jacobian as the Kronecker product of differentiation matrix D and state-size identity |
| sparse-variational-ode-compaction | problem-structure | Integrate only structurally nonzero entries of STM Φ, B_d, C_d in the variational equations |
| spline-policy-parameterization | problem-structure | Parameterize control sequences by spline knots (num_spline_points) to cut search dimension |
| stagewise-variable-ordering-for-structure-detection | problem-structure | Interleave decision variables in stage order (X_k, T_k, U_k) so OCP block structure is auto-detected |
| steady-state-gain-precompute | problem-structure | Solve the DARE once for the steady-state Kalman gain and use it as a fixed gain |
| structural-tearing-alias-elimination | problem-structure | Reduce unknowns with structural transforms (alias elimination, tearing, index reduction) before codegen |
| structure-exploiting-gpu-modeler | problem-structure | Pass repeated support-point structure to ExaModels to cut model and AD time; solve on GPU with MadNLPGPU |
| svd-identifiability-truncation | problem-structure | Use Jacobian SVD to find condition number and weakly identifiable directions, truncate covariance and warn |
| symbolic-lu-inlined | problem-structure | Solve mass-matrix system M x = F with symbolic LU unrolled into C code (no numeric solve per step) |
| symmetric-pair-flux-halving | problem-structure | Symmetric two-point flux: compute half the pairs and skip the diagonal |
| symmetry-in-kernel | problem-structure | Handle symmetric boundaries in-kernel via mirrored evaluation points (store only half the grid) |
| time-resolution-quantization | problem-structure | Quantize future resource maps to 60 s resolution |
| tlsq-denoising | problem-structure | Remove noise bias via total least squares (TLSQ) projection |
| tridiagonal-state-parametrization | problem-structure | Parameterize A in tridiagonal (modal) form to reduce variable count |
| union-by-min-label | problem-structure | On stone placement relabel adjacent friendly chain ids to the min id at once (incremental union), no per-step connected-component recompute |
| unit-rhs-superposition | problem-structure | Solve only 6 unit right-hand sides and linearly combine per flight condition |
| weak-form-integration-by-parts | problem-structure | Move derivatives onto test functions via test-function integrals and integration by parts to avoid differentiating noisy data |
| accuracy-driven-int8-quantization | quantization | Accuracy-criterion autotuned INT8 quantization (Intel Neural Compressor, QDQ) |
| activation-int8-dot | quantization | Quantize activations on the fly to int8 per 32-element block (q8_1 = scale d and d*sum), then integer dot with quantized weights (dp4a, int8 MMA, vdotq) |
| additive-codebook-quantization | quantization | Represent weight groups (in_group 8) as sums of M codebook entries, codes optimized by beam search (weight MSE or XᵀX-weighted activation MSE) |
| awq-activation-aware-scale-search | quantization | AWQ: grid-search channel scale s = x_mean^r / w_mean^(1-r) over r (default 20 points) |
| calibration-absmax-hooks | quantization | Max calibrator accumulates per-axis amax per batch (torch.max), fake-quantizes to E4M3 with 448/amax, single and per-axis CUDA extension paths |
| calibration-range-method-choice | quantization | Choose activation range calibration among ema (default), minmax, iqr (25-75 percentile, outlier-robust); tune representative data and count |
| computed-codebook-decode | quantization | Compute trellis codebook values in 3 instructions via integer-multiply hash + LOP3 (fp16 bit pattern) or dp4a byte sum instead of a memory table |
| double-quant-absmax | quantization | Requantize block scales (absmax) to 8 bits (double quantization) + offset |
| fixed-point-requantization | quantization | int32 accumulate -> (row offset x B zero-point |
| hadamard-rotation-incoherence | quantization | Orthogonal (random Hadamard) rotation spreads hidden-state outliers to reduce low-bit quantization error; offline rotations fold into weights, some via online FWHT |
| hessian-obs-error-compensation | quantization | Column-wise quantize/prune using upper Cholesky factor of inverse layer Hessian (2XX^T), compensate error into remaining columns (OBS), lazy 128-column block updates |
| hqq-zero-point-shrinkage | quantization | HQQ: calibration-free zero-point update via half-quadratic alternating optimization with lp (p<1) shrinkage, 20 iterations, β scaled by κ |
| int4-nibble-shift-unpack | quantization | Unpack signed int4 pairs with 'shl |
| int8-block-quantized-spmv | quantization | Quantize each block-matrix row to uint8 scale + int8 values to cut SpMV bandwidth, sharing the encoding function with CPU |
| int8-dot-instructions | quantization | AVX2/AVX-512: vpmaddubsw (u8xs8->s16 pair sum) + vpmaddwd (x1 widen to s32) + vpaddd |
| lattice-vector-codebook | quantization | E8-lattice (+1/4 shift) 8-dim vector codebook: store 256 magnitudes, recover 7 sign bits and parity by bit ops (2^16 codes in a 1 KB table) |
| layerwise-error-hybrid-quant | quantization | Two-stage mixed quantization: report per-layer full/solo quantization error (cosine, Euclidean) and keep only high-error layers at high precision |
| learned-rounding-hard-sigmoid | quantization | Learn rounding direction (floor+p) with p=clamp(sigmoid(v)(ζ-γ)+γ,0,1), harden to p>0.5 at eval (AdaRound) |
| lop3-magic-number-dequant | quantization | uint8->fp16 by attaching 0x64 exponent byte with __byte_perm and subtracting 1024 |
| lossless-fp4-to-fp8-requant | quantization | Losslessly requantize (1x32) FP4 E2M1 blocks into (32x32) FP8 E4M3 blocks (for the transposed layout in backward) |
| native-int8-train-serve | quantization | Train weights, activations and KV in int8 from scratch so training and serving precision match |
| nf4-blockwise-quant | quantization | Normal-quantile 4-bit codebook (NF4) with blockwise absmax quantization |
| partial-high-precision-layers | quantization | Lite-MP mixed precision: mostly int8, keep sensitive layers (default 10%) in int16/fp16 |
| per-op-quant-recipe | quantization | Per-operator quantization recipe (embedding int4 per-channel, FC int8 dynamic, Conv weight-only, FC block32 int4 OCTAV) |
| per-token-per-channel-absmax-scaling | quantization | Symmetric absmax scales per token (row) for activations and per output channel for weights, restored outside INT8 GEMM |
| per-warp-quant-granularity | quantization | Set quantization scale granularity to MMA fragment ownership (warp, thread) so dequant happens directly in registers |
| post-quant-finetune-continuous-params | quantization | Finetune continuous params beyond frozen codes (sign vectors, scales, norms) layerwise then end-to-end to correct inter-layer effects |
| pow2-hw-aligned-fp8-scale | quantization | Round FP8 scales up to 2^ceil(log2 s) or a device-supported fixed scale set (16^k) so scaling becomes exponent-bit adjustment |
| progressive-two-level-quant | quantization | Two-level quantization: weights to INT8 with per-channel FP scales, then to UINT4 with per-group INT8 scales and zero-points |
| quantization-aware-training-fake-quant | quantization | QAT: fake-quantize weights (per group) and activations (per token) during training with straight-through gradients so deployment matches the integer model |
| quantize-during-pack | quantization | Dynamically int8-quantize LHS activations per row while packing into the kernel block layout (kai_lhs_quant_pack_qai8dxp_f32) |
| runtime-stats-to-parameter-scale | quantization | First N QAT steps gather activation stats into a momentum moving-average buffer, then initialize learnable scale parameters in place |
| sensitivity-mixed-bit-recipe | quantization | Mixed-bit recipe: measure end-to-end PSNR per solo-compressed layer and pick the lowest bit width above threshold |
| sensitivity-weighted-kmeans-palettization | quantization | Build k-means palettes (LUT) weighted by weight sensitivity from squared calibration gradients (Fisher approximation) |
| shift-free-lowbit-dequant-dot | quantization | Prescale inputs by 1/4, 1/16, 1/64 and multiply masked weight bytes: no bit shifts, zero-point corrected afterward via sum(x)·bias |
| smooth-k-int8-attention | quantization | Subtract sequence mean from K to remove channel-bias outliers before INT8 quantization; softmax row-shift invariance keeps results, only LSE corrected |
| smoothquant-outlier-migration | quantization | Equivalent transform migrating activation outliers into weights via channel scales (folded into preceding LayerNorm, zero runtime cost) |
| straight-through-pv-tuning | quantization | PV-tuning: backprop continuous params (codebooks, scales), reassign discrete codes by beam search along dequantized weight update direction (mixable with straight-through) |
| swar-register-level-dequant | quantization | Pack 4 bytes in one uint32 and unpack nibbles with mask (0x0F0F0F0F) and shifts |
| vnni-dot-product | quantization | One VNNI (vpdpbusd) instruction accumulates four u8xs8 products, replacing a 3-instruction sequence |
| weight-only-dequant-on-load | quantization | When hardware MMA lacks FP4, keep only weights 4-bit in DRAM and dequantize B fragments into registers right before use |
| weight-palettization-lut | quantization | Compress weights to k-means palette (LUT) + nbit indices, with per-group palettes |
| zero-point-folding-into-bias | quantization | Store scaled_zeros = scale*zero so dequantization is one FMA w*s - sz |
| batched-rows-per-block-spmv | registers-occupancy | Small-block (nVar 4-6) sparse GPU kernels pack several rows per block (~128 threads) to remove idle warp lanes and low occupancy |
| block-size-specialized-kernels | registers-occupancy | Separate fully unrolled BCSR factorization and multiply kernels per block size (1-6, 8) |
| compile-time-intensity-sweep | registers-occupancy | Bake op repetitions, elements per thread and fusion level as template constants and instantiate one kernel per intensity (fully unrolled, independent register chains) |
| deferred-register-shuffle | registers-occupancy | Defer dependency-stalling register shuffles until after other memory requests are issued to hide latency |
| inline-asm-register-pin | registers-occupancy | Empty inline asm constraints ("+x", "+w,m") pin accumulators and lhs packets in registers to prevent needless GCC/clang spills |
| k-split-intra-block-reduce | registers-occupancy | Add warps without growing the output tile: warps split the same tile along k and reduce in shared memory with a log tree |
| lane-distributed-triangular-solve | registers-occupancy | Lane tid holds rows tid+i*TILE in registers; the owning lane of row j solves and broadcasts (column-oriented forward/back substitution) |
| lane-indexed-constant-packing | registers-occupancy | Pack 4 scalar constants (ln2_hi, ln2_lo, c0 |
| loop-carried-load-reuse | registers-occupancy | For loads shifting by one per iteration, carry the previous value in registers (loop carry) to drop redundant loads |
| occupancy-sized-persistent-grid | registers-occupancy | Read register and shared-memory usage from precompilation, compute occupancy and fix grid to SMs x occupancy |
| occupancy-sized-threads-per-world | registers-occupancy | Get occupancy via wp.get_suggested_block_size and set per-world constraint-row threads for 6 waves, warp-multiple |
| reduction-launch-heuristics | registers-occupancy | Compute reduction block and warp counts from size hints (min 8 elements per thread, up to 32 warps if r>8192) |
| regcap-from-target-occupancy | registers-occupancy | Compute register cap from target block count and set it in -maxrregcount and __launch_bounds__ |
| register-resident-row-softmax | registers-occupancy | Take log2(row length) as a template arg to fix WARP_ITERATIONS, WARP_BATCH and vector width at compile time and keep the whole row in warp registers |
| register-spill-avoid-reload | registers-occupancy | When a row is too big for registers, reload from smem/GMEM instead of spilling; diagnose spills with NCU |
| serpentine-mma-order | registers-occupancy | Traverse mma tiles within a warp in a row-wise zigzag (reuses register B fragments) |
| team-size-from-avg-work | registers-occupancy | Pick a power-of-two team size from mean cluster size (min one warp, recommended cap) |
| warp-shuffle-register-lut | registers-occupancy | Keep a 16-entry dequant table in per-lane registers and look up via __shfl_sync |
| warpgroup-register-reallocation | registers-occupancy | In warp specialization give producer (load) threads few registers (default 40) and split the rest evenly among consumer threads |
| backfill-scheduling | scheduling-batching | Backfill short jobs into gaps without delaying reserved starts of higher-priority jobs |
| batching-strategy-par-iter | scheduling-batching | Auto par_iter batch size from items/threads, with min/max bounds and batches per thread |
| cache-aware-scheduling | scheduling-batching | Sort the queue by longest prefix match (LPM) and DFS weight to maximize cache hits |
| calibrated-auto-offload | scheduling-batching | Calibrate and persist per-element and per-FLOP CPU cost constants and auto-place on CPU/GPU by size threshold |
| central-batched-inference | scheduling-batching | Run all actors' observations through fixed inference_batch_size batches on the learner TPU/GPU (fixed tf.function input_signature) |
| chunked-prefill-token-budget | scheduling-batching | Prefill long prompts in chunks (Pallas chunked_prefill_attention) |
| colocated-sync-vs-disaggregated-async | scheduling-batching | Choose per-task placement: colocated sync for math/code RL, disaggregated async for agentic (SWE) RL |
| continuous-batching | scheduling-batching | In-flight batching with a capacity scheduler (MaxUtilization / GuaranteedNoEvict / Static) |
| cost-model-solved-chunk-size | scheduling-batching | Instead of a fixed prefill chunk size, solve a fitted quadratic cost model cost(q,c) against the step-time budget for max q (<=32,768) |
| cpu-budget-async-case-runner | scheduling-batching | Run cases concurrently within a CPU budget via an asyncio Condition |
| dynamic-inference-batching | scheduling-batching | Inference worker collects requests for up to 25 ms and runs one forward |
| head-start-before-workers | scheduling-batching | Calling thread handles cheap work first and starts workers only if not done within headMs (150 ms); workers take the expensive end |
| karmarkar-karp-seqlen-balance | scheduling-batching | Evenly split sequence workload (24576·L + L²) across DP ranks and microbatches with Karmarkar-Karp differencing |
| kv-event-global-radix-index | scheduling-batching | Router maintains a global radix tree (block hash chains) from worker KV store/evict events and computes per-worker prefix-overlap blocks per request |
| kv-overflow-aware-gpu-sizing | scheduling-batching | Split experiments across the minimum GPU count that avoids KV cache overflow (preemption, re-prefill) and run in parallel |
| lpt-l2-aware-scheduler | scheduling-batching | Assign causal attention tiles longest-processing-time first, swizzled in regions whose K and V fit in L2 (32 MB) |
| m-grouped-contiguous-moe-gemm | scheduling-batching | Group MoE expert GEMMs along M only (N, K fixed) with tokens concatenated block-aligned in a contiguous/masked layout |
| mixed-adapter-batch | scheduling-batching | Apply different adapters per sample within one batch (sub-batch indexing) |
| overprovision-prompts-dynamic-sampling | scheduling-batching | For dynamic sampling (drop all-correct/all-wrong groups), launch extra prompts up to max_additional_running_prompts in advance |
| overprovision-stop-at-quota | scheduling-batching | Generate more offspring (n_offsprings) than the population needs and take results in completion order via Pool.imap_unordered |
| plan-run-load-balanced-schedule | scheduling-batching | CPU builds a work-split plan from batch lengths into pinned buffers with async copy; the GPU kernel (run) only reads the plan |
| prefill-decode-disaggregation | scheduling-batching | Separate prefill/decode clusters + distributed KV cache pool on idle GPU-server CPU, DRAM, SSD, prediction-based early rejection |
| prefix-trie-packing | scheduling-batching | Fold rollouts sharing prefixes into a trie so shared tokens are forwarded once (tree attention) |
| progressive-input-resizing | scheduling-batching | Progressive resolution: start at 0.5x size, last 20% at full size (multiple of 4) |
| repetition-early-truncation | scheduling-batching | Terminate a rollout early when 3,000 consecutive tokens all exceed probability 0.99 |
| slurm-async-submission | scheduling-batching | Submit to Slurm clusters through the same async API |
| small-message-bypass-path | scheduling-batching | Small messages skip pacing (timing wheel) and congestion control and go directly over a cached QP |
| sort-stride-dynamic-batch | scheduling-batching | Sort by length within a chunk, stride-distribute to DP ranks, pad microbatches only to their own max length |
| streaming-executor-backpressure | scheduling-batching | Backpressure halts upstream task issue based on inter-stage queue backlog / downstream capacity ratio and object store budget |
| tail-aware-chunk-gating | scheduling-batching | Defer choices that would leave a tail under half the minimum chunk, avoiding a tiny last chunk (model switch cost) |
| tail-batching-long-rollouts | scheduling-batching | Push prompts with long responses into a few 'long rounds' and balance other steps with short responses only (RollPacker) |
| throughput-ranked-op-selection | scheduling-batching | Among operators passing resource and backpressure checks, pick the next to launch by a ranking function |
| throughput-scaling-batch-size-selection | scheduling-batching | Double batch size in short runs to find where throughput (examples/s) stops scaling, pick the largest batch that still cuts step count (beyond that, diagnose bottleneck) |
| token-budget-dynamic-microbatch | scheduling-batching | Split microbatches by token-sum cap rather than sample count and equalize microbatch counts across DP ranks |
| two-tier-load-cache-routing | scheduling-batching | Route to the least-loaded worker when load imbalance exceeds both absolute and relative thresholds |
| unordered-output-option | scheduling-batching | in_order=False emits finished results immediately so slow tail samples do not block later ones; True restores order via a sorting thread with a prebuffer |
| varlen-packed-sequences | scheduling-batching | Concatenate variable-length sequences without padding; kernels read bos/eos from cu_seqlens (cumulative boundaries) |
| frozen-reference-copy-port-loop | sim-porting | Run CPU->GPU porting in plan, refactor, translate, evaluate rounds |
| gpu-kernel-in-solver-callback | sim-porting | Compute cost and Jacobian with Warp GPU kernels inside a CasADi Callback wired to a CPU NLP solver (IPOPT) |
| pluggable-vector-backend | sim-porting | Swap serial/OpenMP/pthreads/CUDA/HIP/SYCL/RAJA/MPI backends behind one NVector abstraction |
| aos-soa-shuffle-transpose | simd-intrinsics | Convert AoS (xyz xyz...) to SoA (xxx yyy zzz) with shuffles/unpack, process in SIMD, convert back |
| bitmask-ffs-compaction | simd-intrinsics | Gather comparison results into a bitmask via set.gtu.s32.bf16x2 -> prmt -> dp4a and scan once |
| chunked-aosoa-autovec | simd-intrinsics | Fixed-width (8) chunked arrays (AoSoA) + padding to induce compiler autovectorization |
| contiguous-slice-iteration | simd-intrinsics | Take queries as contiguous per-table slices for compiler autovectorization (AVX2) |
| core-type-kernel-dispatch | simd-intrinsics | Select a different GEMM microkernel and packing per ARM core type detected at runtime (A53, A35, A73) |
| float-add-for-int-add | simd-intrinsics | Replace integer adds with 0<=x,y<=2^22 by denormal float adds (__uint_as_float) to avoid integer-pipe contention with compares and bit ops |
| fma-latency-multi-accumulator | simd-intrinsics | To hide FMA latency use independent accumulators >= latency x pipe count (Neoverse V2 FMLA 4 cycles, 4 V pipes) |
| hand-asm-bandwidth-kernels | simd-intrinsics | Hand-written assembly stream kernels with 4x unroll, zmm registers and non-temporal stores to measure the bandwidth ceiling |
| inorder-dual-issue-scheduling | simd-intrinsics | Interleave 64-bit split loads and FMLA for in-order cores (Cortex-A53/A55) |
| isa-feature-tiered-kernels | simd-intrinsics | On llamafile_sgemm entry detect X86_HAVE(AVX/FMA/AVX2/AVX512F/VNNI/BF16...) and dispatch per-file builds (..._amd_avx2.cpp |
| ispc-simd-kernels | simd-intrinsics | Write CPU SIMD kernels in ISPC (uniform/varying overloads) |
| lut-based-lowbit-gemv | simd-intrinsics | Tabulate the 16 ±b combination sums of 4 activations (g=4), computing only half by symmetry |
| masked-tail-handling | simd-intrinsics | memcpy: 0..32 and 33..128 bytes use fixed overlapping front/back loads and stores to minimize branches |
| multi-accumulator-unroll | simd-intrinsics | Unroll the partition loop by num_unroll vectors (preload num_unroll vectors from both ends to free space) |
| overlapping-tail-copy | simd-intrinsics | Handle tail bytes with two overlapping wide loads/stores from front and back (no byte loop) |
| portable-simd-wrapper | simd-intrinsics | Per-intrinsic emulation: simde_mm_add_ps maps to _mm_add_ps on x86 |
| register-blocked-microkernel | simd-intrinsics | Dispatch remaining m,n via (min(m,5)<<4)/min |
| simd-bitmask-classification | simd-intrinsics | Turn 64 bytes into 64-bit masks with vector compares (eq('"'), eq('\\')), classify structural chars and whitespace via a 16-entry low-nibble table (/ 0x20 trick) |
| simd-intrinsics | simd-intrinsics | Implement Vec4/Mat44 with SSE4.1, AVX, NEON, RVV intrinsics in one source; exact difference of products with FMA (Kahan-style error compensation) |
| simd-sorting-network | simd-intrinsics | Partition: two mask_compressstoreu calls with compare mask k |
| size-threshold-memcpy-dispatch | simd-intrinsics | Dispatch copy path by size: memcpy (small) / rep movsb (ERMS) / non-temporal stores (large) |
| sve-predicated-vla-loop | simd-intrinsics | SVE vector-length-agnostic (VLA) loop with svwhilelt predicates, no tail; fixed-length types optional |
| sxtb16-dual-mac | simd-intrinsics | Expand four int8 to two 16-bit pairs with SXTB16, two MACs per SMLAD (DSP extension) |
| target-gated-kernel-form | simd-intrinsics | Choose symmetric matmul form at compile time per target from measurements: column accumulation (24 registers) vs row dot |
| ternary-2bit-int8-dot-simd | simd-intrinsics | Pack ternary weights four 2-bit per byte, then shift and mask |
| user-defined-instruction-replace | simd-intrinsics | Define hardware instructions (SIMD, accelerator) as small semantically equivalent procedures |
| vector-length-agnostic-code | simd-intrinsics | SVE: build fixed-length types with arm_sve_vector_bits and store them like regular batches |
| vector-math-library | simd-intrinsics | exp(x)=2^n(1+poly(r)), reduce r with two-term ln2 hi/lo, build scale by shift-adding integer n into exponent bits |
| block-sparse-dropless-moe | sparsity | Round per-expert token counts up to multiples of 128 to build a block-diagonal sparse topology and run all experts in one block-sparse GEMM |
| live-block-skip | sparsity | Skip dead 16-node blocks that stay zero across the whole solution in every node kernel (smoothing, transfer, CG vector ops) |
| nm-sparse-softmax-boolean-topk | sparsity | Select top N of 4 in registers with 6 compares and boolean majority, no integer conversion (N:M attention sparsity) |
| semi-structured-2-4-sparsity | sparsity | Choose n:m (2:4) semi-structured sparse masks per m columns by minimum OBS score w²/[H⁻¹]²_ii |
| skip-softmax-tile-skipping | sparsity | In flash attention skip softmax, V load and BMM2 for a KV tile whose max score is below the running row max by a log2 threshold |
| softmax-sparsity-grad-filter | sparsity | In backward skip a block matmul when its whole softmax gradient block is below filter_eps |
| sparsity-aware-training-hook | sparsity | One-line sparsity_model(model, optimizer, mode) before the training loop for sparse training targeting NPU sparse inference |
| sparsity-pattern-precompute | sparsity | Prebuild Jacobian and inertia sparsity patterns from element connectivity and reuse them |
| vocab-reorder-by-avg-logit | sparsity | Sort vocabulary by mean logit to cluster negligible entries in the same blocks, raising block-skip rate |
| confidence-scheduled-verification | speculative-decoding | Predict per-draft-token acceptance with a confidence head and verify only the prefix length that maximizes expected throughput on the measured curve (variable instead of fixed 5) |
| dynamic-draft-tree | speculative-decoding | Expand only top_k branches by cumulative log-prob per depth, keep top total_tokens candidates, verify at once with a tree attention mask |
| feature-level-draft-head | speculative-decoding | Draft with a one-layer head extrapolating next features from target-model hidden features (+ previous token embedding), no separate draft model |
| gated-speculation | speculative-decoding | Speculative execution enabled only when profitable (MTP draft + cost-benefit gate) |
| jump-forward-decoding | speculative-decoding | When grammar state uniquely determines the next string, append without model decode; roll back boundary tokens by retokenization |
| mtp-speculative-rollout | speculative-decoding | Use pretrained MTP layers as speculative decoding drafts for rollout (about 90% one-layer acceptance) |
| ngram-prompt-lookup-draft | speculative-decoding | Guess next tokens by n-gram matches in context and cache without a draft model (prompt lookup) |
| rollout-decode-latency-stack | speculative-decoding | Attack single-sample decode latency: fp8 block-quantized rollout + DeepEP low-latency all2all + MTP speculative decoding |
| speculative-rejection-sampling | speculative-decoding | Verify draft tokens in one target-model pass, accept with u<p/q, resample from the residual distribution on rejection |
| candidate-subsampling-acquisition | surrogate-optimization | Maximize the SMBO acquisition only over sampled candidates (default random 1,000,000, max_sample_size) instead of the full grid |
| cost-aware-adaptive-refinement | surrogate-optimization | Sparse-grid adaptive refinement priority = surplus / per-point cost |
| hidden-constraint-pov | surrogate-optimization | Predict failed evaluations (hidden constraints) with a classifier and constrain acquisition by validity probability |
| log-scaled-cost-transform | surrogate-optimization | Linearly scale cost to [0,1] then log-transform before surrogate training |
| multi-fidelity-kriging | surrogate-optimization | Autoregressive multi-fidelity kriging (MFK) with many low-fidelity and few high-fidelity samples |
| surrogate-archive-cap-clustering | surrogate-optimization | Cap the archive to n_max_doe points via LHS-centered clustering to avoid O(n³) surrogate fits |
| surrogate-assisted-infill | surrogate-optimization | Pre-search alpha tournaments and beta generations on the surrogate before true evaluation |
| surrogate-inner-generations | surrogate-optimization | Evolve several generations on a surrogate neural net, then evaluate for real once (NSGA-III ML) |
| surrogate-rank-gate | surrogate-optimization | Quadratic surrogate + Kendall τ test to cut true evaluations (lq-CMA-ES) |
| surrogate-retrain-amortization | surrogate-optimization | Retrain the surrogate once every N proposals |
| weak-greedy-error-estimator | surrogate-optimization | Expand the basis with the max-error training parameter chosen by a cheap error estimator |
| accumulator-as-next-mma-operand | tensor-cores | Convert and permute 16x8 MMA fp32 accumulator fragments to half in registers and feed them as the A operand of the next 16x16 MMA (no shared-memory round trip) |
| amx-tile-gemm | tensor-cores | AMX tile layout TMM0-2=A (3 x 16 rows), TMM3=B, TMM4-6=C: one B tile reused by 3 A tiles, tdpbssd/tdpbf16ps accumulate |
| fp8-v-transpose-in-smem | tensor-cores | FP8 wgmma supports K-major only: transpose V in smem via LDSM.T, byte permute, STSM, and permute P in registers |
| fused-dequant-mma-gemm | tensor-cores | Dequantize 4-bit weights while loading shared-memory tiles; double-buffered ldmatrix + mma.sync m16n8k16 GEMM |
| matrix-extension-outer-product | tensor-cores | With fast_mode and bf16 support convert fp32 inputs to bf16 for BFMMLA kernels (interleaved_bf16fp32_mmla_8x12) |
| symmetric-gram-half-compute | tensor-cores | For symmetric outputs like X·Xᵀ compute only upper tiles and fill the lower triangle by transposed register-tile stores (half the GEMM work) |
| tensor-core-mma-fragments | tensor-cores | ldmatrix.x4 (four 8x8 b16 tiles) -> mma.m16n8k16, 32-bit smem addresses via cvta |
| w4a4-int4-tensorcore-gemm | tensor-cores | Quantize activations at runtime to per-token symmetric INT4 with nibble packing, CUTLASS int4b_t tensor-core GEMM (INT32 accumulate) + row/column scale dequant |
| wgmma-async-warpgroup-mma | tensor-cores | Keep one WGMMA always in flight with delay_release=1 + wgmma_wait(1) so the tensor-core pipeline never drains |
| acquire-release-phase-handshake | thread-sync-reduction | Lock-free transaction protocol passing one atomic phase value (posted/complete) with acquire/release |
| adaptive-poll-interval | thread-sync-reduction | Poll completion at 1/10 of recent mean task time (clipped 1e-7 to 1 s): about 10% latency without busy waiting |
| append-only-journal-storage | thread-sync-reduction | Journal (append-only log) storage: file lock (symlink/O_EXCL) only on append, lock-free reads replay incrementally via size snapshot + line offset cache |
| async-periodic-param-pull | thread-sync-reduction | Request parameters asynchronously via ThreadPoolExecutor(1) every update_period steps/time and swap on arrival (actors never wait) |
| atomic-chunk-work-stealing | thread-sync-reduction | Dedicated mjBatch pool with nthread workers including the caller |
| atomic-compare-minmax | thread-sync-reduction | Min/max reductions via omp atomic compare when supported, else fall back to critical |
| atomic-scatter-residual-assembly | thread-sync-reduction | Accumulate per-element local residuals and Jacobians into global vectors/matrices with Kokkos::atomic_add |
| avoid-shared-atomic-on-hot-path | thread-sync-reduction | Update the worker idle mask (shared cache line) atomically only on idle/active transitions, never while working (drops 2N atomic RMW per pump) |
| batch-outer-parallel-inner-serial | thread-sync-reduction | Batched OCP/sim solvers: OpenMP parallel per problem, library-internal threads fixed to 1 to avoid oversubscription |
| batched-amax-reduction | thread-sync-reduction | Gather amax of all FP8 tensors into a global buffer, torch.cat, one all-reduce(MAX) + one fused amax/scale update kernel |
| batched-signal-thread | thread-sync-reduction | A dedicated signal thread drains engine->Python callbacks from a buffer in bulk (take_all); engine thread continues without lock or GIL waits |
| block-idle-threads-on-queue | thread-sync-reduction | Idle threads block on queue get to release the GIL (no polling); only the generate thread is non-blocking |
| bounded-inflight-semaphore | thread-sync-reduction | Cap in-flight tasks with a semaphore (default 2x workers) to prevent memory blowup and queue waits |
| bounded-queue-backpressure | thread-sync-reduction | Bound the wait queue with maxQueueSize but keep slightly more than batchSize so workers never starve |
| branch-sharded-prefix-index | thread-sync-reduction | Share only a shallow routing prefix tree; deep branches go by anchor to thread-pool (or remote) shards, each single-owner, updated and queried lock-free |
| cgroup-aware-worker-count | thread-sync-reduction | Worker count from the smaller of cgroup v2 cpu.max / v1 cfs_quota, shares and sched_getaffinity instead of os.cpu_count |
| cub-block-primitives | thread-sync-reduction | Use CUB block-level primitives (BlockRadixSort etc.) inside kernels instead of hand-written smem sort/reduce |
| decoupled-lookback-scan | thread-sync-reduction | Single-pass scan: each tile publishes status (INVALID/PARTIAL/INCLUSIVE) and resolves its prefix by sliding a 32-predecessor warp window backward |
| dedicated-stage-thread-pool | thread-sync-reduction | Give CPU-heavy, large-buffer-allocating stages a dedicated thread pool to cut shared-pool contention and cross-arena jemalloc page faults |
| device-side-signal-sync | thread-sync-reduction | Inter-process sync via device-side signals incrementing/busy-waiting symmetric-memory counters instead of IPC events (host barrier at launch) |
| device-work-queue-polling | thread-sync-reduction | Workers and scheduler poll the device-memory queue tail index with ld.acquire |
| dynamic-work-queue-threads | thread-sync-reduction | Fetch block ids with atomic fetch_add (relaxed), reserving the next block before computing the current one to hide atomic latency |
| float-flip-atomic-max | thread-sync-reduction | Flip float sign bits into order-preserving uint keys and pack (depth/index) into one uint64 for argmax in a single atomic_max |
| generation-ring-buffer-pubsub | thread-sync-reduction | Keep topic data in a power-of-two ring buffer with write position from an atomic generation counter (fetch_add) |
| generation-weight-sync-lock | thread-sync-reduction | Async mutex so generation and weight broadcast never overlap on the same engine |
| graph-coloring-partitions | thread-sync-reduction | Color edges in groups so same-color threads accumulate in parallel without atomics; fall back to edge-loop + vertex-loop reducer when coloring is inefficient |
| hierarchical-reduction-cluster-dsmem | thread-sync-reduction | Reduce in memory-hierarchy order: thread (registers) -> warp shuffle -> block (smem) -> cluster (DSMEM, st.async+mbarrier) |
| lagged-metric-logging | thread-sync-reduction | Cache current-step loss and print only the previous step's value so the host never waits on the device and overlaps next-step data loading |
| lazy-cooperative-packing | thread-sync-reduction | compare_exchange_strong on a packing state array (kNotStarted/kInProgress/kFinished) |
| lock-free-shm-broadcast-ring | thread-sync-reduction | Broadcast schedule results across ranks via a /dev/shm power-of-two ring buffer + per-rank lock-free atomic cursors (release/acquire) |
| lockfree-job-queue | thread-sync-reduction | Lock-free queue on a fixed-size freelist (counter-tagged 64-bit pointers against ABA), semaphore waits, wake only as many as jobs |
| lookback-backoff-delay | thread-sync-reduction | Fixed/exponential/jitter __nanosleep backoff when spinning on predecessor tiles, per-architecture tuned constants |
| loss-spike-skip-update | thread-sync-reduction | If loss or grad norm exceeds the 128-step mean + 6σ, multiply by a step_factor=0 tensor to skip the update without host sync |
| manual-gc-schedule | thread-sync-reduction | Disable Python auto GC (gc.disable), gc.collect(1) on all ranks at the same step every N steps, gc.freeze for permanent objects |
| materialize-then-reduce-over-atomics | thread-sync-reduction | Instead of all threads atomic_add to one Jacobian address, write unique slots in a (point x obstacle) buffer and reduce with array_sum(axis=1) |
| memory-aware-worker-count | thread-sync-reduction | Workers = min(cores/2, 6, memory budget / (120 MB + 40 B x file chars)); serial if two do not fit |
| monotonic-event-counter-deps | thread-sync-reduction | On task completion bump an event counter with atom.add.release and enqueue the next task only when counter+1 == triggers x iteration |
| multi-reduction-single-launch | thread-sync-reduction | Multiple vector dots (DotProdMulti) and linear combinations in one grid=nvec kernel with one reduction buffer copy |
| numa-cpu-binding | thread-sync-reduction | Per-NUMA-node subpools: bind threads and memory to nodes (numa_bind, hwloc), per-node weight copies and work distribution (NumaJobDistributor) |
| parallel-section-task-amortization | thread-sync-reduction | Create worker tasks once per parallel section and reuse across parallel loops (no per-loop task creation and wakeup) |
| per-device-serial-worker-pool | thread-sync-reduction | Device thread pool with one serial worker per accelerator (submit_serial) |
| per-job-event-instead-of-polling | thread-sync-reduction | Replace N waiting threads polling under the queue lock with per-job threading.Event.wait(), removing lock acquisition |
| per-thread-clone-shared-state | thread-sync-reduction | Clone a shared regex object per thread (128) and select by thread ID hash, removing internal scratch lock contention |
| per-thread-lockfree-event-queue | thread-sync-reduction | Write instrumentation events directly to per-thread-token lock-free queue slots, update only tail with release |
| per-thread-model-data-pool | thread-sync-reduction | Keep all time-varying state in one mjData per thread |
| periodic-lock-yield | thread-sync-reduction | Release the global lock every 2 s during long searches to serve RPCs |
| pin-memory-single-thread | thread-sync-reduction | Limit the pin-memory copy thread with torch.set_num_threads(1) so it does not hog CPU cores |
| pthread-create-pinning | thread-sync-reduction | Intercept pthread_create via LD_PRELOAD to pin new threads to chosen cores, excluding management threads by skip mask |
| publish-triggered-callback-scheduling | thread-sync-reduction | Consumers register via registerCallback instead of polling topics |
| read-before-atomic | thread-sync-reduction | Check the condition with a plain load before atomic RMW to avoid cache-line ping-pong and counter overflow |
| reader-sharded-rwlock | thread-sync-reduction | RwLock with reader counts sharded 8 ways by thread index for read-every-request, write-rarely tables |
| serial-parallel-threshold | thread-sync-reduction | Loop serially below an entity-count threshold or with one thread |
| sharded-atomic-loop-counter | thread-sync-reduction | Split parallel loop iterations across cache-line-aligned sharded counters (up to 8); workers fetch_add blocks from their home shard, then move on |
| shared-work-queue-threads | thread-sync-reduction | Threads per bus (SPI, I2C, UART) and role instead of per module |
| shm-cross-rank-state | thread-sync-reduction | Same-node ranks and workers share epoch/shard state and local cache via shared-memory arrays, scalars and barriers (no duplicate downloads) |
| shm-flag-spin-wait | thread-sync-reduction | Signal worker completion via shared-memory byte flag spin polling instead of mp.Event (no syscalls), timeout and liveness check every 65536 spins |
| shm-struct-ipc-no-serialization | thread-sync-reduction | Keep request state as ctypes struct arrays in shared memory read/written via from_buffer: no pickle or socket serialization, sockets only signal |
| single-pass-grid-reduction-ticket | thread-sync-reduction | Each block writes a partial sum -> __threadfence -> atomicInc ticket so only the last block sums; no second kernel or host sync |
| snapshot-run-diff-merge | thread-sync-reduction | Serialize target data to a memento and clone the task, run the copy on QThreadPool, merge only the initial/result memento diff back |
| spin-atomic-threadpool | thread-sync-reduction | Wake each work batch with one atomic sign signal (±1); main thread works then spin-waits with PAUSE; no mutex or condvar |
| spin-then-sleep-worker-wait | thread-sync-reduction | Idle workers poll an atomic counter 40 times (up to 4096 on keep-alive) before sleeping on a condvar, removing wakeup cost between parallel fors |
| spin-wait-event-sync | thread-sync-reduction | Spin-wait for GPU completion instead of blocking sync (cudaEventBlockingSync, thread sleeps), removing wakeup latency for short kernels (measurement default) |
| spinlock-blocked-accumulate | thread-sync-reduction | Serialize programs adding into the same gradient row with per-D-segment spinlocks (n_locks), optional Kahan summation |
| static-size-nonzero | thread-sync-reduction | Fix output size as in jnp.nonzero(size=1) to avoid dynamic shapes and host sync |
| targeted-wakeup-no-thundering-herd | thread-sync-reduction | Split workers into A/B condvar teams and wake only as many as jobs; semaphore waiters on a separate channel (no mass wakeup of idle workers) |
| thread-ceiling-below-cores | thread-sync-reduction | Kernel thread cap = 3/4 of pool width; using all logical cores lets one background task delay the closing barrier |
| thread-count-env-cap | thread-sync-reduction | Take thread count from env vars (DRAKE_NUM_THREADS->OMP_NUM_THREADS), capped by hardware concurrency; tests default to 1 thread |
| thread-local-slice-pool | thread-sync-reduction | Reuse transfer slice objects from a power-of-two circular array pool (head/tail mask) and thread-local caches: no allocator lock or new/delete |
| thread-or-process-mapper | thread-sync-reduction | Choose thread or process for parallel transforms; threads when ops release the GIL (decoding, torch) or on free-threaded Python, avoiding serialization |
| thread-oversubscription-guard | thread-sync-reduction | Threading off by default (explicitly enabled at configure) + per-loop thread counts (JC/IC/JR/IR_NT) |
| tile-atomics-to-local-accumulator | thread-sync-reduction | Tile write-conflict-resolution (WCR) parallel maps and accumulate per tile in a temp array first to cut global atomics |
| tma-reduce-atomic-grad-accum | thread-sync-reduction | Accumulate attention-backward dQ (and GQA dK/dV) from shared-memory tiles to global in one TMA reduce (atomic add) instead of per-element atomicAdd |
| torch-num-threads-control | thread-sync-reduction | Set PyTorch CPU thread count with --num-threads |
| two-phase-slab-scatter | thread-sync-reduction | Group cells into z-slabs, even slabs then odd slabs concurrently: two-phase scatter-add without atomics or locks (8-color pass -> 2 joins) |
| values-only-fixed-pattern-assembly | thread-sync-reduction | Sparsity pattern once per mesh, atomic-free assembly writing only values each Newton iteration |
| wake-tree-relay | thread-sync-reduction | Woken workers take part of desired_wake and wake other idle workers in a chain (no serial latency of one thread waking N) |
| warp-aggregated-atomics | thread-sync-reduction | Gather active threads via coalesced_threads(), one leader does atomicAdd(size) and broadcasts the base via shfl: one atomic per warp |
| warp-shuffle-reduction | thread-sync-reduction | Grid-stride loop sums several elements per thread in registers first (reduce6), then intra-warp __shfl_down_sync |
| windows-timer-resolution-1ms | thread-sync-reduction | timeBeginPeriod(1) for the process lifetime to raise Windows sleep resolution from 15.6 ms to 1 ms |
| work-grain-thread-count | thread-sync-reduction | Threads per parallel kernel call = evaluations/GRAIN (10,000) (min 1, capped by point count); small calls stay single-threaded to avoid gather cost |
| auto-reset-in-worker | training-loop | Terminated envs auto-reset inside the worker on the next send |
| autoreset-mode-contract | training-loop | Explicit autoreset timing contract (NEXT_STEP / SAME_STEP / DISABLED) |
| batch-seqlen-schedule | training-loop | Sequence length warmup: increase length linearly over the first 30% (keep multiples of 8) |
| branchless-emit-mask-accumulation | training-loop | MultiSteps: accumulate k mini-steps without Python branches, selecting state via emit-mask multiply and jnp.where |
| cached-first-state-autoreset | training-loop | On reset swap in a cached first state and observation with jnp.where instead of reinitializing; true resets num_resets_per_eval times per eval period |
| causal-time-weighting | training-loop | Weight later time windows by exp(-ε ΣL_j) of cumulative earlier residuals (causal training) |
| chunked-cosim-steps | training-loop | Batch round trips with an external simulator into K-step chunks to amortize IPC cost |
| decimated-rendering | training-loop | Render at a lower rate than physics |
| decoupled-ppo-objective | training-loop | PPO objective separating behavior, proximal and current policies (for off-policy data) |
| frameskip-substeps | training-loop | One agent step = N physics mj_step then one mj_forward (for sensors), N binomially sampled (default deterministic 10) |
| generation-reuse-steps-per-generation | training-loop | Reuse a generated batch steps_per_generation x num_iterations times (less frequent generation) |
| gradient-norm-loss-balancing | training-loop | Update loss weights by EMA of per-term parameter gradient norm ratios (NTK-style) |
| in-process-elastic-retry | training-loop | When Pathways reports a slice failure, catch it in the same Python process and restore the last committed checkpoint, skipping XLA recompilation |
| jittered-collocation-sampling | training-loop | Resample each epoch by adding normal noise (default spacing/4) to uniform or Chebyshev points |
| loss-based-selective-backprop | training-loop | Selective backprop: backprop only the top keep (0.5) fraction of examples by forward loss, only during 50-90% of training |
| multirate-subsampled-update | training-loop | Force physics rate to an integer multiple of control and camera rates and skip the remaining steps |
| paused-lockstep-multistep | training-loop | Keep the sim paused and advance N physics steps via WorldControl multi_step per RL step |
| per-observable-update-interval | training-loop | Compute observations only when needed within substeps via per-observable update_interval, delay, buffer_size |
| per-sim-error-isolation | training-loop | An error in one batched sim keeps only that sim at its previous state with a status flag; others continue (error trap) |
| policy-lag-mask | training-loop | Exclude samples from stale policy versions from the loss via a valids mask + V-trace correction |
| proximal-logp-version-interpolation | training-loop | Approximate proximal-policy log-probs by version-proportional log-linear interpolation of behavior and current log-probs (saves one forward) |
| recoverable-hot-reload-loop | training-loop | Live-edit loop that swallows errors and skips frames |
| relative-loss-balancing | training-loop | Automatic multi-term loss weighting (ReLoBRaLo, SoftAdapt, LR annealing, augmented Lagrangian, PCGrad) |
| reset-from-buffer | training-loop | Sample surrogate-env reset initial states randomly from a real data buffer |
| residual-adaptive-resampling | training-loop | Residual-based adaptive refinement (RAR) + periodic collocation resampling (PDEPointResampler) |
| restart-before-spike-skip-batches | training-loop | On a loss spike roll back to a checkpoint about 100 steps earlier and skip 200-500 batches (assumes bitwise determinism) |
| retrospective-best-checkpoint | training-loop | Run a fixed step count to the end keeping the best N checkpoints and choose afterward (no active early stopping) |
| reuse-linesearch-evaluation | training-loop | Reuse the line search's last (value, gradient) evaluation as the next iteration state |
| rl-generation-pause-weight-sync | training-loop | RPC controller for RL trainers: pause generation, abort/resume in-flight requests, update weights |
| rollout-length-curriculum | training-loop | Curriculum linearly increasing training rollout length T (T -> T-max, reached at curriculum-frac) |
| rtf-zero-unthrottled | training-loop | Real-time factor 0 runs at max speed with no wait between steps |
| sim-clock-scaling | training-loop | Run the sim clock faster than wall clock via ClockSpeed (ScalableClock); fixed dt steps via SteppableClock |
| skip-already-evaluated | training-loop | Do not re-evaluate already evaluated individuals |
| skip-recompile-when-unchanged | training-loop | Skip per-episode MJCF recompilation when the model is unchanged (recompile_mjcf_every_episode=False) |
| skip-trivial-hooks | training-loop | Drop entity hooks with empty bodies (bytecode comparison) from registration to remove call overhead |
| sparse-teacher-logit-distillation | training-loop | In distillation sample only 256 teacher logits per token by teacher probability |
| steppable-clock-lockstep | training-loop | Separate the real-time clock from an external step clock (ContinueForNBaseSteps, ContinueUntilSimTime) so the trainer owns time |
| streaming-minibatch-rl-train | training-loop | Run forward_backward as soon as a minibatch of trajectories arrives, overlapping sampling and training in one iteration without waiting for the full batch |
| subepisode-reference-precompute | training-loop | Generate reference signals for a whole subepisode at once and index them per step |
| substep-processor-pipeline | training-loop | Apply latency, noise and dropout as substep-rate command/measurement processors on batched tensors (domain randomization on GPU) |
| timeout-bootstrap | training-loop | On TimeLimit truncation bootstrap the return with the value of terminal_observation |
| train-inference-mismatch-is-correction | training-loop | Correct rollout-engine vs training-engine log-prob mismatch with truncated or masked importance ratios (TIS/MIS) |
| unchecked-fast-path-ops | training-loop | Separate checked public APIs from unchecked fast_* hot-path functions |
| vecnormalize-stats-persist | training-loop | Save and reload VecNormalize observation/reward normalization stats (consistent eval and resume) |
| vectorized-goal-reward-relabel | training-loop | Externalize the reward as a pure function of (achieved goal, desired goal) for batched relabeling |
| analytic-gradient-vectorized | vectorization | Compute uncertainty gradients for all query points at once with analytic formulas + einsum |
| batched-cfg-doubling | vectorization | Run the conditional and unconditional classifier-free guidance (CFG) passes as one doubled batch |
| batched-element-matrices-einsum | vectorization | Compute per-element local stiffness and transforms as a batched (element, 12, 12) einsum instead of a loop |
| batched-frequency-linear-solve | vectorization | Whole frequency axis via einsum cross-spectra + one batched np.linalg.solve |
| batched-hyperparameter-population-eval | vectorization | Stack J hyperparameter candidates and evaluate with one batched Cholesky/GLS |
| batched-masked-bracket-root | vectorization | Batch per-station scalar root finding as arrays, bracketing sign changes on a 64-point grid |
| batched-primal-derivative-contraction | vectorization | Batch circulation (gamma) and 5 stability derivatives (alpha |
| batched-stateless-evaluate | vectorization | Batched evaluation path without instance state mutation (fast_evaluate) to remove object update overhead |
| batched-sweep-single-call | vectorization | Stack all grid conditions into one array and evaluate in a single analysis call |
| conv1d-gae | vectorization | Compute GAE with conv1d of a γλ geometric filter over the TD-error sequence (trajectory split, padding, truncating terms below threshold) |
| einsum-vectorized-biot-savart | vectorization | Compute the Biot-Savart influence matrix in bulk with einsum and broadcasting |
| group-by-type-vmap | vectorization | Group bodies and actuators by (joint type, tree level) and vmap per group, turning sequential tree traversal into homogeneous batches |
| horner-elemental-thermo-fit | vectorization | Write 9-coefficient NASA thermo polynomials and derivatives as Fortran elemental Horner form taking a shared logT, removing pow calls and enabling vectorization |
| lane-batched-bitwise-eval | vectorization | K-lane batched evaluation and batched tangent sweeps with per-lane accumulation order matching scalar for bitwise identity; lane width chosen by a cost model from tape shape |
| memory-bounded-chunked-vlm | vectorization | Fully vectorized NumPy Biot-Savart influence assembly with 32 MiB working-memory chunking and tolerated shared-edge duplication |
| multi-re-vectorized-surrogate-batch | vectorization | Stack compatible multi-Reynolds polars into one (N_re*N_alpha, 25) matrix for a single GEMM batched inference, then slice out |
| pairwise-broadcast-interactions | vectorization | Multi-agent pairwise checks (distance, angle, hit) in one [n,n] broadcast |
| prefix-scan-vectorization | vectorization | Vectorize a sequential recurrence as one cumulative XOR (scan) |
| simd-loopvectorization-eval | vectorization | Expression-tree evaluation with LoopVectorization (turbo) SIMD + Bumper bump allocator (experimental) |
| simd-stage-pairing | vectorization | Pack two independent RK stages into one SIMD vector to evaluate RHS together |
| stack-postfix-program-execution | vectorization | Execute prefix tokens on a reversed stack for vectorized evaluation over all data |
| time-vectorized-trajectory | vectorization | Compute all time nodes as one vector (num_nodes array + integration matrix instead of a time loop) |
| vectorized-acquisition-local-search | vectorization | Optimize the acquisition with vectorized strategies (Eagle/random) + jax.lax.fori_loop in one jit (proposal batch 25, up to 75,000 evals) |
| vectorized-ode-all-nodes | vectorization | Vectorize ODE components over num_nodes, evaluating all collocation points in one call; diagonal Jacobian declared with rows=cols=arange |
| vectorized-population-eval | vectorization | Evaluate the whole population at once (vectorized Problem); elementwise via starmap/joblib/GPU runners |
| vectorized-segment-id | vectorization | Assign segment (event) ids with one diff->ne(0)->cum_sum expression |
| zobrist-xor-reduce | vectorization | Compute Zobrist hashes for repetition detection via table gather + lax.reduce(bitwise_xor) and compare against history arrays in bulk |
| agent-rules-file | verification | Accumulate user corrections as one-sentence rules in rust/RULES.md included in every agent prompt; on stall detection stop and ask the user |
| allocation-budget-test | verification | Enforce zero heap allocations during simulator AdvanceTo in tests with a LimitMalloc guard |
| ambiguity-fallback-exact-path | verification | Route only ambiguous cases where rounding could change results (grazing, endpoints, ties) to the slow single-sensor path; batched results stay bitwise identical |
| anti-cheat-port-checks | verification | Gate rejects hardcoded recorded values, running the original or other programs, reading record files, fewer tests/asserts, unwrap/panic and excessive line counts |
| atomic-order-nondeterminism-budget | verification | Allow ~1e-15 differences from GPU atomicAdd ordering; bitwise match via a separate build option |
| bagged-ensemble-validation | verification | Bootstrap SINDy ensemble (20) + validation MSE to drop divergent members, choose mean/median/random coefficients |
| bagging-ensemble-sparse-regression | verification | Robustify sparse models via data bagging and library ensembles |
| batch-invariant-kernels | verification | Batch-invariant kernels: forbid split-K/stream-K so reduction order does not change with batch size |
| beat-baseline-perf-test | verification | Performance regression test passes only if it beats the wrapped baseline algorithm by a margin |
| bit-accurate-python-golden-model | verification | Co-simulate with a bit-accurate reference model emulating RTL fixed-point ops with Python integers |
| bitwise-deterministic-rl | verification | Bitwise-reproducible RL runs via deterministic inference (SGLang) + Megatron deterministic mode + fixed NCCL Ring and cuBLAS workspace |
| bootstrap-uncertainty-ranges | verification | Bootstrap confidence intervals for eigenvalues and subspace distances |
| check-out-of-bound-debug | verification | In debug mode the compiler inserts bounds checks on every global index |
| commit-bisection-regression | verification | When a nightly A/B metric shifts over 7%, bisect between commits to find the perf regression commit |
| compile-time-conformance-check | verification | Resolve port/state schema and type conformance checks at @generated codegen time for zero cost on the normal path |
| complex-step-derivative-check | verification | Machine-precision derivative checks with a complex-step build (TacsScalar=complex) |
| coord-check-verification | verification | Coord check: train a few steps at varying widths and plot per-layer mean activation size (l1) to confirm width independence and catch parameterization bugs |
| counter-based-rng | verification | Counter-based Philox/Threefry RNG (key + counter, no stored state) |
| dataset-checksum-verify | verification | Verify input identity with md5/sha256 checksums after dataset download |
| derivative-check-utility | verification | Utility comparing user gradients and Hessians against finite differences |
| deterministic-atomics-scatter-sort | verification | Replace float atomic accumulation with scatter-sort-reduce and counter-allocation atomics with a record->sort->scan->execute two-pass for bitwise identity across runs |
| deterministic-ordered-merge | verification | Assemble parallel results in model order and capture trace logs to replay in order, bitwise identical to serial |
| deterministic-per-particle-rng | verification | Deterministic per-particle RNG in parallel regions (derived from base seed) |
| deterministic-reduction | verification | Bitwise-deterministic sums via shared-memory block tree reduction + two-stage reduce instead of atomicAdd |
| differential-fuzzing | verification | Run original and port side by side on new seeds to find mismatches the recording missed; add cases with --keep |
| doc-snippet-regression-test | verification | Extract code blocks from docs (skill references) via AST and regression-test them with CPU fakes |
| domain-gated-fast-path | verification | One generic reference implementation + fast path enabled only for exact types, dtypes and size ranges, auto-fallback outside, public API unchanged |
| dual-backend-env-switch | verification | Force numpy or pure-Python array backend via env var and test both |
| early-stopping-replay-audit | verification | Replay past experiment data to estimate in advance whether the best trial would have been early-stopped and the savings |
| equivalent-param-remap-hook | verification | Remap parameters via a state_dict load hook so optimized modules accept original weights unchanged |
| exact-op-precision-consistency | verification | Unify ops making the same decision at the same precision (fp32), exact top-k instead of approximate, accepting slight efficiency loss |
| fd-step-size-ladder | verification | Choose finite-difference sensitivity step size by scanning a ladder and save the evidence file |
| file-end-marker-sync | verification | Judge files written by external programs complete only when size is stable and an end marker is present |
| float-relative-tolerance-parity | verification | Floats compared loosely only as /e-a/ <= tol*max(/e/,/a/,1), above 1e-6 needs explicit approval; ints, strings and 3 vs 3.0 exact |
| forbid-cuda-sync-guard | verification | Wrap the hot path in a forbid_cuda_sync() scope using torch.cuda.set_sync_debug_mode('error') |
| formal-verification-cdc | verification | Prove clock-domain-crossing and control-FSM properties with SymbiYosys formal verification |
| formally-verified-profiler-core | verification | Formally prove sampler and attribution logic in Lean and check against extracted code |
| graph-address-census | verification | Inspect data_ptr and shape of every tensor baked into a CUDA Graph before and after reset, asserting against rebinding (p.data=...) |
| harmonic-mean-nan-guard | verification | When both neighbors have k=0, turn the harmonic-mean 0/0 NaN into 0 with nan_to_num right after assembly |
| held-out-replay-cases | verification | Hide every 5th recorded call (k%5==4) from the agent and replay only at verify; on failure mask values as '(held out) f(...)' |
| held-out-workload-variants | verification | Randomly drawn hidden workload variants after submission (structure, normalization changes) prevent overfitting tuning to the benchmark |
| independent-oracle-tests | verification | Check 90 parts against analytic (69) and independent-kernel FreeCAD (21) by volume, area, centroid, bbox (rel 1e-3) and Hausdorff distance |
| index-derived-seeding | verification | Derive sim i's RNG seed from (study seed, index) so inputs are identical regardless of serial/parallel or worker count |
| known-failures-ratchet | verification | Gate fails when a case in known-failures.txt starts passing (requires deleting the line); the list only shrinks |
| large-paired-result-audit | verification | Independent audit of 17,372 before/after result pairs (34,744 calls): no convergence loss, no outer-iteration change, max objective difference 0.0 |
| local-rng-streams | verification | Local generator per call instead of global RNG |
| no-silent-skip-bench | verification | Benchmarks and tests must not pass silently when the required device is missing or setup fails |
| ood-confidence-mahalanobis | verification | Calibrate output confidence by Mahalanobis distance to the training input distribution |
| parity-assert-before-bench | verification | Before speed comparison assert compiled and GPU versions match the plain version in outputs and gradients |
| peak-relative-tolerance | verification | Floats rel 1e-9, absolute tolerance scaled by the max magnitude of the same list or array (1e-9*scale) |
| physics-divergence-guard | verification | Turn MuJoCo warnings (divergence) into exceptions and retry on reset failure |
| recorded-call-replay-parity | verification | Rerun the real workload and record up to 500 real calls of the hot function |
| reduction-order-nondeterminism | verification | Show that float addition order and atomicAdd change reduction results to set determinism and precision policy |
| reference-convergence-points | verification | Judge normal range of submission convergence speed from multi-seed reference convergence point (RCP) logs per batch size |
| reversible-marked-block-swap | verification | Swap functions by appending a marked block to the end of the original module |
| sdc-deterministic-replay-checksum | verification | Deterministically rerun a suspicious step immediately and compare per-device intermediate checksums to pinpoint silent data corruption (SDC) devices within minutes |
| seeded-bit-reproducible-stochastic | verification | Seed on every stochastic entry point; fixed seed gives bitwise reproducibility |
| shadow-dual-run | verification | Run original and port side by side, return the original result and journal only mismatches (MODE=old/shadow/new, per-unit kill switch) |
| source-fingerprint-staleness | verification | Store the original source hash (sha256) at record time in state.json; on change warn stale and fail enable/check |
| static-batch1-shape-constraint | verification | NPU compilation needs batch 1 and static shapes: fix dummy input batch to 1 at export and check input names |
| true-on-policy-bitwise-sampler | verification | Make sampler and trainer bitwise identical so sampler-trainer log-prob KL is 0 (no importance correction needed) |
| unpaced-lockstep-seed-batch | verification | Run Monte Carlo unpaced (--rtf 0) in lockstep so results depend only on the seed; derive all sensors and turbulence from one seed |
| weekly-validator-node-quarantine | verification | Weekly automatic validators (memory test, GEMM stress, intra-node allreduce bandwidth) remove bad nodes from scheduling + 5-minute checkpoints |
| adaptive-step-continuation | warm-start-continuation | Adaptive Δt and parameter embedding from update size (success x1.2, failure x0.5), Newton damping growing x1.2 from 1.0 |
| analytic-initial-guess | warm-start-continuation | Initial guess from the vacuum (drag-free) analytic solution -> few LM iterations |
| arc-length-continuation | warm-start-continuation | Cylindrical/Crisfield arc-length continuation + halve arc length on negative discriminant |
| as-rti-advanced-step | warm-start-continuation | AS-RTI: extra iterations at levels A-D (linear system reuse to full iteration) in the preparation phase from the predicted state |
| bagging-warm-start-parallel | warm-start-continuation | Warm-start BOP-DMD bootstrap trials from the initial solution, parallel with Dask |
| bitwise-key-factor-reuse | warm-start-continuation | Compare QP Hessian pattern and values fully via to_bits and reuse the Cholesky factor when equal; promote pre-rotation inverses to cache only after cross-call reuse is confirmed |
| coarse-solve-then-refine-restart | warm-start-continuation | Coarse-mesh first solve -> field mapping -> refinement -> resnap, then second solve |
| coarse-to-fine-warm-start | warm-start-continuation | Interpolate the previous solution onto each refined grid as the initial guess (re-solve) |
| complexity-continuation-schedule | warm-start-continuation | Continuation schedule fixing then gradually doubling mesh complexity per stage |
| contact-warm-start | warm-start-continuation | Warm-start with previous-frame contact impulses + bias-free relaxation pass |
| dynamically-consistent-cold-guess | warm-start-continuation | Cold-start guess as a dynamically consistent 'hold in place' trajectory rather than linear interpolation |
| elliptic-initial-guess | warm-start-continuation | Initial guess from an elliptic circulation distribution |
| feasibility-driven-multiple-shooting | warm-start-continuation | FDDP: start with multiple-shooting gaps open and shrink gaps and cost together via line search (+ thread-count-based hybrid shooting segments) |
| first-step-normalization | warm-start-continuation | First step without curvature info uses 1//d/, later steps start at alpha=1 |
| freeze-variables-as-parameters | warm-start-continuation | Freeze variable categories as parameters, swapping values without rebuild |
| history-hotstart-replay | warm-start-continuation | Hot start from a history file replaying previous run evaluations in order |
| hotstart-coldstart-freshstart-api | warm-start-continuation | Generated C API with three init paths: hotstart, coldstart, freshstart |
| incremental-persistent-update | warm-start-continuation | Persistent solver interface pushes only added, removed or changed constraints/variables/params to the solver (per-check disable options) |
| krylov-subspace-recycling | warm-start-continuation | Recycle harmonic Ritz vector subspaces between restarts with FGCRODR (deflation) |
| lagged-term-extrapolation | warm-start-continuation | In transient analysis extrapolate lagged terms (flux, viscosity) from the two previous steps under CN instead of nonlinear iteration |
| lhs-initial-guess-screening | warm-start-continuation | Use the Latin hypercube sample with the smallest residual as the initial guess |
| load-continuation-step-halving | warm-start-continuation | Load continuation raising σ from 0 to 1; on convergence failure halve step and restore previous state, stop at min step |
| miqp-warm-start | warm-start-continuation | Warm-start mixed-integer best subset selection (MIOSR) with previous coefficients |
| ml-warm-start-solver | warm-start-continuation | Blend ML surrogate predictions with potential flow as high-fidelity solver initial guess (hybrid initialization) |
| multistart-lhs-hyperparam | warm-start-continuation | Batch-optimize GP ARD hyperparameters from multiple random starts and ensemble the top few |
| neighbor-solution-warm-start | warm-start-continuation | Warm-start cache and SMBO training data from previous search data (DataFrame) |
| nominal-snapshot-fork | warm-start-continuation | Staged runs: run the nominal scenario once, saving model copies at each fault injection time (ctimes) |
| param-sweep-warm-start | warm-start-continuation | In parameter sweeps warm-start the next solve from the previous solution (continuation) |
| persistent-backend-parameter-update | warm-start-continuation | On re-solve update only MOI.Parameter values without rebuilding model or solver (persistent backend) |
| persistent-subproblem-modify-rhs | warm-start-continuation | Add subproblem constraints once and reuse by changing only the right-hand side |
| phase-restart-checkpointing | warm-start-continuation | Save algorithm state (alg_data CSV, legacy pkl) and force data each generation, resume from warm_start_generation |
| physics-informed-initial-guess | warm-start-continuation | Iterative solver initial guess as linear temperature along load direction i/(len_x-1) (0 for periodic perturbation problems) |
| picard-then-newton | warm-start-continuation | A few Picard iterations then switch to Newton + relaxation factor schedule |
| preconditioner-reuse-rebuild-threshold | warm-start-continuation | Reuse the AMG hierarchy and rebuild when iteration count exceeds a threshold |
| quasi-newton-coupling-reuse | warm-start-continuation | Accelerate fixed-point coupling with IQN-ILS quasi-Newton + past time-window column reuse + QR filter |
| scoped-bitexact-run-memo | warm-start-continuation | Within one edit solve scope memoize LM runs by a hash of all inputs read (sketch, placement, values, start-point bits, iteration cap) |
| search-direction-heuristic | warm-start-continuation | Change quadrant search order and bracket direction by operating condition (signs of Vx, Vy) so the root is found in the first quadrant |
| shifted-warm-start-mpc | warm-start-continuation | 10 Hz replanning CEM MPC: shift previous distribution by 0.1 s, seed from a maneuver library, two elite mean/variance updates, C++ reduced predictor |
| skip-rebuild-when-unchanged | warm-start-continuation | Skip rebuild on steps with unchanged mesh and topology, reuse setup |
| solver-cache-reinit | warm-start-continuation | Reuse a solver cache built by init via reinit!(u0, p, bounds) for repeated solves and warm starts |
| solver-warm-start | warm-start-continuation | Warm-start CG from the previous displacement each SIMP iteration; restart max-eigenvalue power iteration from the stored eigenvector (cold 8 -> warm 3) |
| subspace-warm-start-pem | warm-start-continuation | Use subspace identification (N4SID) solution as the PEM nonlinear optimization initial guess |
| time-window-marching | warm-start-continuation | Split the time domain into windows trained sequentially, using the previous window's end prediction as the next initial condition |
| warm-start-center-sample | warm-start-continuation | When evaluating nearby samples in parallel warm-start the rest from the center sample solution, reuse common computation via a skip mechanism |
| warm-start-hpo-from-previous-trials | warm-start-continuation | Transfer-learning adapter training a multi-task GP on related past experiment data (with task-selection cross-validation) |
| warm-start-seed-rollback | warm-start-continuation | Reuse the EqSolution workspace and last converged seed (temperature, moles, active condensed phases) across sweeps, auto-rollback to a safe seed on nonconvergence |
| warm-started-continuation-sweep | warm-start-continuation | In T2 lift-coefficient sweeps reuse the last converged angle of attack as initial guess and on first failure refine only the boundary interval without cold restart |
| lazy-set-const-dirty-level | preprocessing-reduction | Mark model constant changes with a dirty level and recompute only as much as needed |
| privileged-clean-measurements | training-loop | Feed noise-free privileged observations to the critic and noisy observations to the policy |
| tf32-cudnn-autotune | precision | Enable TF32 matmul and cuDNN autotune to speed up convolutions and matmuls |
| inference-mode-eval | postprocessing-reduction | Run eval and rollout under inference_mode to remove autograd recording cost |
| tracy-optional-profiling-zones | diagnose | Optionally enable Tracy profiling zones to find hotspots without overhead |
| clear-memory-between-benchmarks | measurement | Clear GPU memory and caches between benchmarks to remove cross-measurement interference |
