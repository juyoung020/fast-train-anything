# card: datapath

Stages training metrics, episode statistics, checkpoints, and host inputs asynchronously alongside the GPU step. Time goes to pageable copies, per-step host syncs, main-thread serialization, and CPU-side preprocessing.

## Design decisions

### Device-side aggregation (B2)
Reduce episode and step metrics on device inside the graph and copy compact summaries at the logging cadence.
- `postprocess-in-graph` — Use when episode returns, lengths, and loss averages reduce on GPU before D2H staging.
- `masked-episode-stats` — Use when per-env episode return and length accumulate in a device buffer with branchless done masks.
- `output-variable-subset` — Use when the spec tracks only a subset of state fields, cutting D2H payload size.

### Pinned staging and async overlap (B9)
Transfer through a bounded ring of pinned host slots on a side stream and drain on a background thread.
- `pinned-host-staging` — Use when staging metrics or checkpoints for asynchronous DMA at full PCIe bandwidth.
- `async-output-copy-stream` — Use when decoupling D2H staging from the compute stream with event fences.
- `double-slot-copy-compute-overlap` — Use when overlapping host serialization of slot N with GPU copy into slot N+1.

### Checkpointing and serialization
Persist flat binary safetensors atomically from one contiguous arena snapshot.
- `checkpointable-loader-state` — Use when resumable checkpoints store Philox RNG counters and step index alongside weights.
- `atomic-checkpoint-write` — Use when persisting checkpoints via temp file, fsync, and atomic rename on the writer thread.
- `multi-tier-emergency-checkpoint` — Use when frequent pinned-RAM snapshots pair with slower disk persistence.

### Preprocessing and minibatch RNG
Run normalization and deterministic shuffling on GPU inside the training step.
- `gpu-offload-preprocessing` — Use when observation normalization, casting, or augmentation runs directly on GPU buffers.
- `deterministic-shuffle-permutation` — Use when minibatch index permutations derive statelessly from (seed, epoch) via Philox.

### Streaming cache hints
Stream write-once staging buffers with non-allocating hints to preserve L1/L2 residency for training state.
- `l1-no-allocate-epilogue` — Use when writing staging or rollout buffers that stay cold until the next stage.
- `tma-cache-hint-evict-first` — Use when streaming large read-once or write-once staging tiles on sm_90+.

## Built in
Skeleton: upfront arena (`arena_once`), SoA buffers (`soa_buffers`), captured graph (`single_graph`), stream/event plan (`stream_plan`). Parts: pinned async log/checkpoint staging (`async_io`), 128-bit streaming tiles (`tile`), reductions (`reduce`), Philox RNG (`philox`).

## More
`tfa onto search "pinned host staging async checkpoint safetensors"` for everything else; `tfa card datapath --all` for all 154 ids.

## Reference (154 techniques)

### data-pipeline (64)
- persistent-disk-result-cache — Reuse the timing cache when periodically rebuilding engines during training (for evaluation) (repos: 5, evidence: UCBCFD/AirDbM)
- pinned-host-staging — Eliminates the cost (seconds) of allocating pinned memory every checkpoint; offload same-shaped state into reusable buffers. (repos: 5, evidence: ByteDance-Seed/ByteCheckpoint)
- zero-copy-framework-interop — In JAX sim + PyTorch training, pass observations while keeping them on the same GPU. (repos: 5, evidence: LuoXueling/MechFoundry)
- in-memory-replica-recovery — Resume without remote storage even if a whole node is replaced. (repos: 3, evidence: intelligent-machine-learning/dlrover)
- replicated-tensor-dedup-save — Eliminates per-save global planning (collectives) and duplicate writes. (repos: 2, evidence: ByteDance-Seed/ByteCheckpoint)
- shared-memory-index-passing — In multiprocess collection, replace pickling observations with shared tensors + index queues (repos: 2, evidence: alex-petrenko/sample-factory)
- bfd-sequence-packing — Build batches with the same token count but no padding (effective bsz 1) (repos: 2, evidence: axolotl-ai-cloud/axolotl)
- checkpointable-loader-state — Save data loader state together with model checkpoints (repos: 2, evidence: google/grain)
- content-hash-build-cache — Manage dataset preprocessing, observation tables and generated kernel caches with input-hash keys so only changed items are rebuilt (repos: 2, evidence: DroneDB/DroneDB)
- craq-read-any-replication — For read-heavy workloads (training data, checkpoint loads), place data so all replicas serve reads. (repos: 1, evidence: deepseek-ai/3FS)
- eager-npz-weight-preload — In worker processes or eval loops, keep small surrogates/tables memory-resident instead of reading from disk each call, and lazy-cache (LRU) … (repos: 1, evidence: jxjo/AirfoilEditor)
- failed-run-artifact-cleanup — For failed training runs, delete checkpoints and keep only logs and curves to protect disk space (repos: 1, evidence: OwenTWebb/slipstream)
- fingerprint-metrics-cache — Cache evaluation metrics by config fingerprint to skip re-evaluating the same checkpoint. (repos: 1, evidence: NVIDIA/physicsnemo-cfd)
- in-memory-restart-and-breakpoint-persist — Resume in seconds without remote storage reads for the common process-only failures. (repos: 1, evidence: intelligent-machine-learning/dlrover)
- lazy-columnar-query — Write offline RL/surrogate training data preprocessing as lazy queries that read only needed columns/rows and materialize once. (repos: 1, evidence: ImperialCollegeLondon/PyProBE)
- load-time-resharding — Removes conversion scripts when resuming with a different GPU count after a failure, or moving training checkpoints straight into eval/RL … (repos: 1, evidence: ByteDance-Seed/ByteCheckpoint)
- minibatch-fitness-full-hof — In evolutionary/search-based learning, compare candidates cheaply on small random batches and use full evaluation only for final adoption and checkpoint … (repos: 1, evidence: astroautomata/PySR)
- multi-disk-mirror-read — For large-dataset streaming training, put copies on disks on different controllers and split reads. (repos: 1, evidence: JustVugg/colibri)
- neat-packing-segment-ids — Even when packed, samples do not see each other, removing padding without contamination (repos: 1, evidence: hiyouga/LlamaFactory)
- numpy-inference-no-framework — Export only the weights as arrays so a trained surrogate can be used from CasADi, JAX or numpy. (repos: 1, evidence: peterdsharpe/NeuralFoil)
- page-aware-quasi-random-order — For replay/offline RL datasets larger than memory, read in chunks and shuffle within chunks (repos: 1, evidence: libffcv/ffcv)
- resumable-append-log — Checkpoint long evaluation and data-generation jobs with an index log so only the remainder runs after an interruption. (repos: 1, evidence: RocketPy-Team/RocketPy)
- shared-weights-version-poll — Inference process decides whether to update by comparing a version integer instead of receiving weights every step (repos: 1, evidence: alex-petrenko/sample-factory)
- shm-checkpoint-async-persist — Save to memory often (e.g. every few dozen steps), to disk rarely — reduces steps lost on failure. (repos: 1, evidence: intelligent-machine-learning/dlrover)
- size-balanced-write-buckets — In parallel writes the slowest thread determines total save time, so balance by size. (repos: 1, evidence: ByteDance-Seed/ByteCheckpoint)
- usrbio-shared-ring-zero-copy-io — Dataloaders with many small random sample reads fill SSD/RDMA bandwidth via shared-ring batched submission instead of POSIX read. Shuffle/prefetch layers … (repos: 1, evidence: deepseek-ai/3FS)
- async-retry-exponential-backoff — Wrap distributed training/remote eval workers so they do not die on transient errors (storage, HTTP 429). Unrelated to training speed … (repos: 1, evidence: llnl/hubcast)
- batched-paged-ingestion — When loading large logs/trajectories into a DB, use batch writes instead of per-record writes, with resumable page tokens. (repos: 1, evidence: DLR-SC/VESA2)
- block-shuffle-cache-limit — When using a large dataset on a node with a small disk, tune cache size through the shuffle range (repos: 1, evidence: mosaicml/streaming)
- bounded-prefetch-pump — Fill I/O in the background while the main thread launches kernels so the GPU never waits for data (repos: 1, evidence: NVIDIA/physicsnemo)
- changed-only-sync — Sync sim→observation buffers only for changed entities (dirty set) — wins in scenes with many static objects (repos: 1, evidence: gazebosim/gz-sim)
- checkpoint-restart-optimizer — Long HPO campaigns save the cumulative population each batch to resume after interruption without wasted evals. (repos: 1, evidence: jbussemaker/SBArchOpt)
- chunk-and-slab-io — Bundle hundreds of small parameter tensors into one file to cut save latency (repos: 1, evidence: meta-pytorch/torchsnapshot)
- chunked-resumable-archive — When building offline datasets or eval archives takes hours, resume from the stop point via per-chunk completion marks and hashes. (repos: 1, evidence: GH-X-ST/Nausicaa)
- control-data-plane-split — Move checkpoints and replay data directly between workers without routing through a central server (repos: 1, evidence: kvcache-ai/Mooncake)
- dependency-versioned-result-cache — In multidisciplinary design optimization and interactive exploration, skip expensive VLM/aero recomputation when non-aero parameters like mass or propulsion change. (repos: 1, evidence: byuflowlab/flightlab)
- deterministic-shuffle-permutation — Restoring the data position on resume is O(1) - no need to save shuffle state. (repos: 1, evidence: marin-community/levanter)
- direct-io-gds-chunking — Read large numpy datasets with O_DIRECT/GDS that bypass the page cache (repos: 1, evidence: NVIDIA/DALI)
- expiring-token-cache — Estimate: minor auxiliary use such as not reissuing remote experiment-tracking/storage auth tokens on every request. (repos: 1, evidence: llnl/hubcast)
- fast-sandbox-crun-tmpfs — Keep code-RL reward computation from blocking rollouts. (repos: 1, evidence: ref/moonshot)
- freshest-state-first — When bandwidth between asynchronous actor and learner runs short, send weights and state as overwrite-latest-only copies to bound latency (repos: 1, evidence: TetherLRS/TetherLRS)
- gpu-entropy-coding-compression — When bandwidth bottlenecks sending large tensors (checkpoints, KV) between nodes, shrink them with GPU entropy coding (repos: 1, evidence: LMCache/LMCache)
- gpu-segment-tree-per — Keep prioritized sampling on the GPU to remove CPU round trips for replay sampling and priority updates (repos: 1, evidence: pytorch/rl)
- hash-delta-sync — Skip transferring items with identical hashes when syncing checkpoints/replay data remotely (repos: 1, evidence: DroneDB/DroneDB)
- hostmem-ckpt-then-hdfs-broadcast-restore — Goodput of large-scale training. (repos: 1, evidence: ref/bytedance)
- incremental-remote-cache — In HPO with many accumulated trials, do not re-read the whole DB on every proposal. (repos: 1, evidence: optuna/optuna)
- length-bucketed-batching — Reduces padding waste when batching variable-length episodes/sequences (repos: 1, evidence: huggingface/peft)
- logical-physical-batch-dispatch — Avoid every host preprocessing when hosts outnumber the batch. (repos: 1, evidence: apple/axlearn)
- lowrate-index-hires-cache — Two-tier storage - always keep low-resolution indexes of bulk rollout/telemetry logs and regenerate full resolution from the source on request. (repos: 1, evidence: b14ckyy/Kite-GC)
- manifest-sampling-without-replacement — Manage shard consumption deterministically so the same data is not seen again on resume. (repos: 1, evidence: mlfoundations/open_lm)
- ocdbt-aggregated-checkpoint-files — Lower checkpoint save QPS and latency (repos: 1, evidence: google/tensorstore)
- offline-artifact-disk-cache — Cache tables/surrogates on disk but invalidate with a hash key of inputs (geometry, grid, code version) (repos: 1, evidence: leadsgroup/RCAIDE_LEADS)
- opportunistic-direct-io — For large data read only once, use Direct I/O so as not to pollute the page cache (repos: 1, evidence: rapidsai/kvikio)
- persistent-shared-eval-store — Multiple HPO workers on the same host share evaluation results via SQLite and resume after interruption. (repos: 1, evidence: gfo-project/Gradient-Free-Optimizers)
- rank0-dispatch-broadcast-batch — Avoid duplicate reads for unshardable streaming datasets (repos: 1, evidence: huggingface/accelerate)
- rendezvous-zero-copy — Pass large tensors between processes via shared memory/IPC handles instead of copies, and overlap GPU<->NIC with a piece pipeline (repos: 1, evidence: openucx/ucx)
- restart-from-population-folder — Record long searches to disk per individual and generation to resume exactly after an interruption. (repos: 1, evidence: nasa/GlennOPT)
- sharded-interleaved-input-pipeline — In data-driven sim (log replay), hide decoding and preprocessing in CPU parallelism to remove accelerator idle (repos: 1, evidence: waymo-research/waymax)
- sharded-sequential-io — Bundle offline-RL and imitation-learning trajectories into shards of hundreds of MB and read them at sequential bandwidth even from remote … (repos: 1, evidence: webdataset/webdataset)
- sliding-window-dataset — Unfold sequence data for system identification into windows before training to remove indexing cost during training. (repos: 1, evidence: tonegas/nnodely)
- sqlite-wal-incremental-vacuum — When accumulating experiment results and eval records in SQLite, use WAL for read/write concurrency. (repos: 1, evidence: b14ckyy/Kite-GC)
- streaming-shuffle-buffer — When shuffling replay and trajectory streams within a memory cap, trade randomness against memory with the buffer size (repos: 1, evidence: webdataset/webdataset)
- versioned-shared-job-cache — inferred: in an eval/render job server, merge evaluation requests for the same checkpoint and cache results by input hash (repos: 1, evidence: K-Dense-AI/k-dense-byok)
- zmq-ipc-req-rep-bridge — For step-synchronous communication with external simulator processes, use IPC sockets and request-reply correlation instead of TCP to cut overhead and … (repos: 1, evidence: JacopoPan/aerial-autonomy-stack)

### postprocessing-reduction (27)
- multi-tier-emergency-checkpoint — Long training uses two-tier checkpoints (frequent local + infrequent remote) to reduce both save cost and lost time (repos: 2, evidence: ref/google)
- postprocess-in-graph — Shrink NPU->host output to only above-threshold candidates, removing PCIe transfer and CPU postprocessing (repos: 2, evidence: DEEPX-AI/dx-compiler)
- headless-training-mode — Provide a mode that turns off visualization/logging paths entirely in training loops. (repos: 2, evidence: hanruihua/ir-sim)
- output-variable-subset — Preallocate and store rollout records only for fields used in training and metrics (no full state logging) (repos: 2, evidence: nasa/fmdtools)
- device-callback-logging — When all training is under jit, handle logging via callbacks instead of pulling it out of the loop (repos: 1, evidence: luchris429/purejaxrl)
- fuse-small-pre-post-ops — Absorb normalization, positional encoding and dtype casts around the main op into the main kernel's prologue/epilogue (repos: 1, evidence: deepseek-ai/FlashMLA)
- masked-episode-stats — Put logging stats in the env state, update inside jit, and output only once per update (repos: 1, evidence: luchris429/purejaxrl)
- sequential-loop-cpu-fallback — For small sequential loops (recursive evaluation after a rollout, etc.), do not launch a kernel per step on the GPU … (repos: 1, evidence: wilsonrljr/sysidentpy)
- atomic-checkpoint-write — So the previous checkpoint is not corrupted if a long run dies during saving. (repos: 1, evidence: kyegomez/OpenMythos)
- background-lz4-stream-compression — Compress training logs and rollout streams with LZ4 in a separate thread to reduce PCIe, network and disk load (repos: 1, evidence: wolfpld/tracy)
- c-extension-io-parser — For repeated large-text post-processing such as parsing training logs and datasets, use a native parser with a row-count pre-pass + … (repos: 1, evidence: nasa/cape)
- case-property-cache — A status board for large experiments (hyperparameter sweeps) caches per-run state and invalidates only on change (repos: 1, evidence: nasa/cape)
- eval-generation-length-cap — Cut eval-loop tail latency (a few long generations) to preserve training iteration speed (repos: 1, evidence: huggingface/peft)
- gumbel-max-fused-sampling — Finish RL-rollout action sampling (discrete actions, tokens) in a single Gumbel-max kernel without softmax or sorting to cut post-processing (repos: 1, evidence: turboderp-org/exllamav3)
- incremental-kmp-stream-parse — Parse rollout outputs (before reward computation) incrementally. (repos: 1, evidence: deepseek-ai/deepseek-recipe)
- packed-bitmask-logit-mask-kernel — Send discrete action masking as bit packs instead of a bool tensor to cut H2D volume 32x and apply in … (repos: 1, evidence: mlc-ai/xgrammar)
- persisted-per-stage-state-cache — For long preprocessing pipelines (dataset generation, feature extraction), save per-stage results with content sharing so a restart skips recomputation. (repos: 1, evidence: tangency-labs/solidcraft)
- replica-parallel-save — Every GPU saves 1/N of data-parallel replicated weights, cutting D2H and write time to 1/N (repos: 1, evidence: google/orbax)
- sampled-periodic-eval-set — Instead of hundreds of validation matches, run a fixed sample of matches at step intervals to cut eval time that … (repos: 1, evidence: google-research/tuning_playbook)
- separate-eval-job-from-checkpoints — Evaluation does not stall training accelerators (repos: 1, evidence: google-research/kauldron)
- single-consumer-history-queue — Move training-loop logging/checkpoint writes to a queue and separate thread to avoid step latency. (repos: 1, evidence: DLR-RM/RAFCON)
- single-step-history-storage — In population-based training such as evolution, SMC and replay, carry only the last needed state and keep only scalars (phi, … (repos: 1, evidence: nasa/pysips)
- sorting-free-sampling — Sample large discrete action spaces for RL policies on the GPU without sorting or host round trips (repos: 1, evidence: flashinfer-ai/flashinfer)
- tiered-result-archiving — Limit disk use of checkpoint and rollout-record retention by a per-stage policy (originals only for recent ones, the rest bundled … (repos: 1, evidence: nasa/cape)
- time-and-step-checkpoint-policy — Limit checkpoint frequency by wall clock to fix the save-cost fraction. (repos: 1, evidence: marin-community/levanter)
- worker-columnar-transfer — Build training-log and trajectory post-processing into column arrays in a separate worker and hand them over zero-copy so the main … (repos: 1, evidence: rubenCodeforges/ardudeck)
- zero-copy-serialization — For checkpoint and replay storage, use raw bytes + a metadata manifest instead of torch.save (pickle) (repos: 1, evidence: meta-pytorch/torchsnapshot)

### preprocessing-reduction (27)
- content-hash-solve-cache — Cache expensive preprocessing and training results of the same config by input hash to skip reruns. (repos: 3, evidence: camUrban/PteraSoftware)
- offline-sequence-packing — Pack batches of uneven-length sequences/episodes to remove padding FLOPs and stragglers together. (repos: 3, evidence: NVIDIA-NeMo/Megatron-Bridge)
- convert-once-columnar-cache — Compute frozen-encoder outputs once and store them (repos: 2, evidence: AI-Hypercomputer/maxdiffusion)
- cheap-feasibility-precheck — First filter physically impossible search candidates with cheap checks, and on failure resample with a smaller perturbation. (repos: 2, evidence: jxjo/Xoptfoil2)
- gpu-offload-preprocessing — Fuse observation-image preprocessing (resize, normalize, frame stack) into one GPU kernel instead of the CPU to remove dataloader stalls (repos: 2, evidence: NVIDIA/DALI)
- alternating-flip-augmentation — Two consecutive epochs see exactly opposite orientations, increasing augmentation diversity while removing RNG/mask cost. (repos: 1, evidence: KellerJordan/cifar10-airbench)
- dataloader-init-fast-path — Removes startup delay (minutes) of large data blends - suspect inter-rank barriers first. (repos: 1, evidence: NVIDIA-NeMo/Megatron-Bridge)
- greedy-knapsack-packing-bisect — Pre-pack sequences into cutoff_len rows before training to remove runtime padding/sorting (repos: 1, evidence: hiyouga/LlamaFactory)
- jit-compiled-data-pipeline — Compile CPU loops like observation preprocessing and reward computation with Numba nogil for thread parallelism instead of processes (zero serialization … (repos: 1, evidence: libffcv/ffcv)
- per-stage-concurrency-pipeline — Split decode, augmentation and collate into stages and give more concurrency only to expensive stages (repos: 1, evidence: facebookresearch/spdl)
- prefix-bit-bucket-shuffle — Run dataset dedup, sort and shuffle preprocessing as independent per-partition jobs. (repos: 1, evidence: deepseek-ai/smallpond)
- preprocess-two-stage-index — Lazily parse only the fields used from dataset records to cut data-loader CPU time (repos: 1, evidence: simdjson/simdjson)
- proxy-model-hard-example-selection — Cut compute by feeding the big model only informative samples from replay buffers/datasets based on a cheap model's loss (proxy-model … (repos: 1, evidence: KellerJordan/cifar10-airbench)
- regex-validated-bulk-numeric-parse — When reading CFD/sim output as training data, convert byte blocks to NumPy in one shot instead of token-level parsing, and … (repos: 1, evidence: gerlero/foamlib)
- versioned-table-cache — Eliminate table-generation cost at training start via cache, invalidated by config hash (repos: 1, evidence: CoolProp/CoolProp)
- cache-deterministic-prefix-offline — Move fixed preprocessing like tokenization out of training (repos: 1, evidence: google/seqio)
- compiled-index-builder — Big Python loops such as building billion-token indexes go to a C++ extension + disk cache. (repos: 1, evidence: EleutherAI/gpt-neox)
- disable-gc-during-import — Shorter startup for eval/restart jobs (repos: 1, evidence: google-research/t5x)
- distill-io-cache — In repeated evaluation/distillation, compute teacher outputs on the same data once and cache them. (repos: 1, evidence: astroautomata/SymTorch)
- gpudirect-storage-read — Read large offline datasets and checkpoints straight into the GPU, removing one CPU-memory copy step (repos: 1, evidence: rapidsai/kvikio)
- operator-fusion-map-chain — Merge several preprocessing stages into one function so inter-process serialization happens once (repos: 1, evidence: ray-project/ray)
- precompiled-binary-thermo-db — Remove the repeated text-parsing preprocessing cost from simulator initialization that uses large property and species tables. (repos: 1, evidence: nasa/cea)
- precomputed-teacher-cache — In distillation/draft training with a frozen teacher, cache teacher outputs. (repos: 1, evidence: deepseek-ai/DeepSpec)
- sequence-packing-fixed-shape — Pack variable-length episodes/sequences into fixed-length chunks to fix shapes (removes recompiles and padding waste). (repos: 1, evidence: kyegomez/OpenMythos)
- shard-to-learner-in-actor — Let the collection thread do transfer and batch assembly to learner devices so the learner GPU never idles waiting for … (repos: 1, evidence: EdanToledo/Stoix)
- shm-ipc-zero-copy — Pass multiprocess env observation arrays via a shared-memory ring buffer with only indices in the queue (repos: 1, evidence: google/grain)
- streaming-cache-quick-start — Do not wait for preprocessing as a separate stage - produce in the background and consume for training from the … (repos: 1, evidence: marin-community/levanter)

### verification (9)
- bit-determinism-test — For RL env regression tests, run a CPU single-thread build twice and compare bitwise; check GPU only against tolerance (repos: 6, evidence: breuerpeter/nexus)
- parity-assert-before-bench — Before torch.compile, GPU migration or kernel swaps, check outputs and gradients on identical inputs and only measure speed if they … (repos: 2, evidence: clementdumeril/WingJEPA)
- agent-rules-file — In training optimization sessions, persist user-stated rules (e.g. FP32 allowed, determinism required) to a file and apply them to later … (repos: 1, evidence: erkamyaman/rust-anything)
- deterministic-ordered-merge — Fix assembly order so results before and after parallelization can be compared bit-for-bit. (repos: 1, evidence: CNCKitchen/meshStep)
- domain-gated-fast-path — Enable the environment step's CUDA/compiled path only in supported configurations and use the original path otherwise - guarantee results by … (repos: 1, evidence: optiland/optiland)
- check-out-of-bound-debug — Catch silent out-of-range writes in GPU kernels at the development stage (repos: 1, evidence: taichi-dev/taichi)
- dataset-checksum-verify — Before speed-comparison experiments, check by hash that the input data and initial-condition files are the same (repos: 1, evidence: mlcommons/training)
- reference-convergence-points — When introducing a new training setup, first check that it falls within the convergence-curve distribution of 5-10 seeds of the … (repos: 1, evidence: mlcommons/training)
- true-on-policy-bitwise-sampler — Remove numerical mismatch from the causes of RL training instability. (repos: 1, evidence: ref/thinkingmachines)

### async-pipelining (7)
- tma-multicast-cluster — On Blackwell two SMs share one MMA, halving input loads (repos: 4, evidence: HazyResearch/ThunderKittens)
- tma-cache-hint-evict-first — Move large contiguous blocks like token/observation batches with one TMA instruction instead of per-thread loads; use evict_first for data not … (repos: 2, evidence: deepseek-ai/FlashMLA)
- overlap-cpu-schedule-gpu-forward — In RL rollout/training loops, overlap logging, post-processing and next-batch prep with GPU execution offset by one step. (repos: 2, evidence: deepseek-ai/DeepInfer)
- async-producer-semaphore-pipeline — Overlap data decoding/preprocessing with the consuming (training) stage via a semaphore pipeline (repos: 1, evidence: halide/Halide)
- async-submit-callback-ring — Switch on-board policy inference to async submit + callbacks to overlap preprocessing, transfer and NPU execution (repos: 1, evidence: DEEPX-AI/dx_rt)
- loop-unroll-double-buffer — In lax.scan rollouts and layer loops, use unroll=2 to overlap next-iteration data preparation with current compute (repos: 1, evidence: openxla/xla)
- parallel-collect-train-threads — Overlap collection and updates in off-policy training on real robots or slow sims to cut wall-clock time. (repos: 1, evidence: DLR-RM/rl-baselines3-zoo)

### measurement (7)
- setup-warmup-outside-timer — Keep compile/init cost as a separate number, neither hidden nor mixed in. (repos: 3, evidence: FluidsBench/fluidsbench-submission)
- n-trial-mean-accuracy-benchmark — Judge speed recipes by 'time to reach the same mean target' (multiple seeds for RL). (repos: 1, evidence: KellerJordan/cifar10-airbench)
- pacing-lag-report — In real-time-constraint evaluations (e.g., a 16.67 ms control period), leave the late-step count and max delay in the result file … (repos: 1, evidence: onurtuncer/Hemerion)
- profiler-warmup-active-window — Skip the first training iterations (compilation, cache allocation) and record only a few steady-state steps, with multiple ranks starting at … (repos: 1, evidence: pytorch/kineto)
- robust-outlier-warning — If the first step (compilation, allocation) spikes, drop it with warmup, and treat middle outliers as system interference and re-measure (repos: 1, evidence: sharkdp/hyperfine)
- scoped-timing-profile-first — Measure training-throughput improvements per scope first; keep a change only if it passes profile evidence -> single-variable change -> repeated … (repos: 1, evidence: NVIDIA/skills)
- tukey-outlier-classification — Do not discard the tail of the step-time distribution (GC, checkpoint saves); count it separately (repos: 1, evidence: bheisler/criterion.rs)

### diagnose (4)
- isolated-pipeline-benchmark — Measure the RL environment/data side separately and check the Amdahl bound first. (repos: 1, evidence: AI-Hypercomputer/maxtext)
- on-demand-trace-trigger — For RL training that runs for hours, capture a trace only at the moment a problem is seen without restarting (repos: 1, evidence: pytorch/kineto)
- out-of-process-sampling — Attach py-spy record/dump to long-running RL training processes to immediately find Python-side bottlenecks (env step, logging, dataloader) (repos: 1, evidence: benfred/py-spy)
- per-step-exec-time-logging — Continuously record per-cycle latency of real-time policy inference/control loops to watch tail latency. (repos: 1, evidence: andrealaffly/ACSL-flightstack)

### kernel-structure (2)
- demote-loop-unique-atomics — Let the compiler turn an atomic += the user habitually writes into a plain operation only when safe (repos: 1, evidence: taichi-dev/taichi)
- embed-solver-in-graph — Make the whole simulation (integration + lookup tables) one compiled function and get parameter gradients with SUNDIALS sensitivities/AD (repos: 1, evidence: PineTreeLabs/archimedes)

### simd-intrinsics (2)
- vector-math-library — Vectorized exp for softmax and GAE discount computation (repos: 4, evidence: ARM-software/optimized-routines)
- aos-soa-shuffle-transpose — Transitional fix converting existing AoS sim state to SoA only at SIMD kernel entry (repos: 1, evidence: intel/optimization-manual)

### autotuning (1)
- benchmark-gated-fusion — A static-shape training loop is compiled once and used long, so the long compile of max-autotune and benchmark_fusion is worth … (repos: 1, evidence: pytorch/pytorch)

### jit-compilation (1)
- static-args-recompile-guard — Avoid graph recompilation when freezing some parameters mid-training. (repos: 10, evidence: KellerJordan/cifar10-airbench)

### launch-sync (1)
- lazy-graph-eval-batching — Minimize synchronization points in a training loop with one eval per step (loss and parameters together) (repos: 1, evidence: ml-explore/mlx)

### memory-layout (1)
- l1-no-allocate-epilogue — Streaming cache hints for write-once, never-read outputs (log-probs, rollout buffer writes) (repos: 1, evidence: gau-nernst/learn-cuda)

### vectorization (1)
- vectorized-segment-id — When splitting long trajectory logs at episode/stage boundaries, number them with a cumsum expression instead of a Python loop. (repos: 1, evidence: ImperialCollegeLondon/PyProBE)
