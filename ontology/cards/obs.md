# card: obs

Builds observations, rewards, and termination flags from simulation state, and resets finished environments. Time goes to repeated global reads of state across separate obs, reward, and reset kernels, warp divergence on resets, and wide observation stores.

## Design decisions

### Fusion
Combine observation extraction, reward computation, termination checks, and masked reset in one pass over state.
- `fused-obs-reward-reset` — Use when obs, reward, done, and reset read and update the same env state in one env step.
- `elementwise-chain-fusion` — Use when observation scaling, clipping, and reward terms form an elementwise chain.
- `multirate-subsampled-update` — Use when slow sensors or derived observables update on a coarser cadence than physics.

### Layout and bandwidth (B3)
Write directly into [T, feature, env] rollout slots and cache block-shared constants in shared memory.
- `shared-memory-stencil-cache` — Use when every thread in a block reads shared normalization stats, lookup tables, or static geometry.
- `coop-lanes-obs-write` — Use when wide per-env observation vectors benefit from cooperative warp lanes for coalesced writes.
- `bf16-obs-storage` — Use when rollout obs_buf traffic dominates DRAM bandwidth and policy inputs accept bf16 within L1/L2 tolerance.

### Branchless resets and RNG (B8)
Select between stepped and reset state with masks driven by contract RNG draws inside the captured graph.
- `mask-instead-of-branch` — Use when done flags select between stepped state and reset state on the GPU.
- `ic-pool-masked-reset` — Use when resetting an environment is costly and a precomputed initial-state pool can be indexed by a Philox draw.
- `cached-first-state-autoreset` — Use when reset restores a cached nominal state plus small randomized perturbations.

### Precision and coordinate transforms
Compute local-frame transforms in registers and match the raw or scaled units declared on every interface buffer.
- `relative-coordinates` — Use when observations express positions or headings relative to the agent frame.
- `static-small-matrices` — Use when observation builders apply fixed-size 3D rotations, quaternions, or frame transforms per env.

### Launch shape (B5)
Map one thread per environment for compact observations and hoist episode-constant setup out of the rollout loop.
- `thread-per-entity` — Use when each env observation and reward computation stays register-resident.
- `hoist-invariant-precompute` — Use when task parameters, reference curves, or masks stay constant across an episode.

## Built in
Skeleton: SoA buffers (`soa_buffers`), upfront arena (`arena_once`), captured graph (`single_graph`), flag enums (`flag_enum`). Parts: 128-bit coalesced tiles (`tile`), deterministic reductions (`reduce`), Philox RNG (`philox`).

## More
`tfa onto search "masked reset initial state pool"` for everything else; `tfa card obs --all` for all 75 ids.

## Reference (75 techniques)

### preprocessing-reduction (15)
- preprocess-normalize-in-model — Declare policy observation preprocessing in one place so calibration, inference and training use the same chain (repos: 2, evidence: DEEPX-AI/dx-compiler)
- fixed-k-heap-observation — Variable count of nearby objects into a fixed-size observation tensor, O(N log K) with only per-thread local memory (repos: 1, evidence: Emerge-Lab/gpudrive)
- gpu-resident-dataset-augmentation — Keep small observation/image datasets (offline RL buffers, sim render output) GPU-resident and augment with GPU batch ops — removes CPU … (repos: 1, evidence: KellerJordan/cifar10-airbench)
- lookup-table-normalize — Send pixel observations to GPU as raw uint8 and normalize on GPU via lookup table — saves 4x PCIe (repos: 1, evidence: libffcv/ffcv)
- precompute-once-augment-cache — Do deterministic preprocessing once rather than every epoch; only the stochastic part per step. (repos: 1, evidence: KellerJordan/cifar10-airbench)
- pregenerated-task-bank — Avoid expensive task/terrain generation at reset; sample by index from a prebuilt bank (repos: 1, evidence: dunnolab/xland-minigrid)
- shared-prep-once-broadcast — Compute shared environment assets (terrain/map preprocessing) once and broadcast instead of recomputing per worker. (repos: 1, evidence: CNCKitchen/meshStep)
- aligned-binary-tensor-format — Store observation and action arrays as aligned raw bytes instead of pickle/JSON for zero decoding on load (repos: 1, evidence: webdataset/webdataset)
- full-batch-no-dataloader — Remove DataLoader overhead in small-data and collocation training (repos: 1, evidence: PINA-org/PINA)
- input-pipeline-profile-checklist — Check whether per-step device-to-host metric syncs like loss.item() break async prefetch. (repos: 1, evidence: google-research/tuning_playbook)
- narrow-dtype-h2d-widen-on-gpu — Transfer observations/indices at minimal precision and widen on device. (repos: 1, evidence: deepseek-ai/DeepSpec)
- on-gpu-data-generation — In surrogate training, keep the data-generating sim on the same GPU and feed tensors directly per batch (repos: 1, evidence: NVIDIA/physicsnemo)
- preprocessing-result-cache — Build batch metadata (boundaries, indices) once per step and share it across all layers (repos: 1, evidence: fla-org/flash-linear-attention)
- scan-over-classes-mask-composite — If pixel observations are needed, render on-device to eliminate CPU preprocessing and transfer; use symbolic observations when possible (repos: 1, evidence: MichaelTMatthews/Craftax)
- topk-filter-observation — Shrink the observation to a fixed K to reduce policy-network input and memory (repos: 1, evidence: waymo-research/waymax)

### memory-layout (14)
- shared-memory-stencil-cache — Load the pointer bundle all threads read into shared memory once to eliminate repeated global loads (repos: 6, evidence: omlins/ParallelStencil.jl)
- static-small-matrices — Keep low-dimensional vehicle/joint states as fixed-size value types to remove per-step heap allocation (same idea as register residency in GPU … (repos: 3, evidence: JuliaDynamics/DynamicalSystems.jl)
- pad-strides-to-alignment — Aligning observation dims and hidden widths to multiples of 8/16/64 takes the tensor-core path without padding copies (repos: 2, evidence: pytorch/pytorch)
- batch-state-rows-memory-by-threads — Keep thousands of CPU envs as a state matrix; workers load/store rows and the policy input stays a contiguous array. (repos: 1, evidence: google-deepmind/mujoco)
- isbits-immutable-outputs — Fixed-size SVector/isbits obs and reward structs copy into batch buffers without per-step heap allocation (repos: 1, evidence: e271828e/Flight.jl)
- coop-lanes-obs-write — In thread-per-entity sims with long observation vectors, spread only the write stage across lanes to merge memory transactions (repos: 1, evidence: PufferAI/PufferLib)
- inplace-rhs-remake — Do not create a new problem every episode - reuse it by changing only initial values and parameters. (repos: 1, evidence: SciML/ModelingToolkitCourse)
- layout-transpose-elimination — Find and remove inverse transpose pairs in observation-preprocessing/policy graphs that mix NCHW/NHWC (repos: 1, evidence: ARM-software/armnn)
- lazy-representation-cache — When a CPU environment needs several attitude representations in observations, convert only what is actually requested to cut redundant trigonometric … (repos: 1, evidence: paparazzi/paparazzi)
- list-append-then-stack-rollout — In differentiable rollouts (BPTT, DPC), switch time-axis accumulation to list + stack to remove quadratic copying in the horizon length. (repos: 1, evidence: pnnl/neuromancer)
- pad-to-multiple-bound-shapes — Prevents shape explosion (compile, cuDNN plan cache) with variable-length inputs (repos: 1, evidence: huggingface/trl)
- per-thread-scratch-buffers — Remove temporary array allocation inside parallel loops (repos: 1, evidence: trixi-framework/Trixi.jl)
- preallocated-derivative-buffer — So that the RHS function does not create a new array on every call (Python, CPU sim) (repos: 1, evidence: upb-lea/gym-electric-motor)
- reusable-workspace-inplace — Preallocate output buffers in repeated evaluations (sims inside optimization) to eliminate GC. (repos: 1, evidence: JuliaControl/ControlSystems.jl)

### training-loop (14)
- ic-pool-masked-reset — On reset copy saved state instead of rebuilding the model (repos: 6, evidence: gyuLee21/2026_AI_Pilot_Challenge-1st_Solution)
- multirate-subsampled-update — Compute sensors and observations slower than physics only at the needed period (use a masked version in batched environments) (repos: 3, evidence: e271828e/Flight.jl)
- cached-first-state-autoreset — For environments with expensive resets, move auto-reset out of the env and swap in from a pool of pre-generated initial … (repos: 2, evidence: google/brax)
- auto-reset-in-worker — Remove Python branches for done handling in the training loop and finish resets in the environment layer (repos: 1, evidence: sail-sg/envpool)
- hotloop-dead-compute-removal — Guard with fixed tests that observations/rewards stay the same after speed cleanups. (repos: 1, evidence: gyuLee21/2026_AI_Pilot_Challenge-1st_Solution)
- staggered-episode-start — Reduce simultaneous reset spikes and within-batch correlation. (repos: 1, evidence: gyuLee21/2026_AI_Pilot_Challenge-1st_Solution)
- timeout-bootstrap — Avoid value estimation bias by not treating time truncation as termination. (repos: 1, evidence: DLR-RM/stable-baselines3)
- autoreset-mode-contract — Check and pin the mode so vector env and training loop share the same autoreset semantics (prevents GAE boundary bugs). (repos: 1, evidence: Farama-Foundation/Gymnasium)
- per-observable-update-interval — Emulate sensor latency/low-rate sensors while skipping unneeded observation compute (repos: 1, evidence: google-deepmind/dm_control)
- privileged-clean-measurements — In asymmetric actor-critic, keep noise models in the device layer and unify sim/real policy inputs under the same keys. (repos: 1, evidence: google-deepmind/mujoco_playground)
- skip-recompile-when-unchanged — For envs with costly resets, reset only state and skip model rebuild when structure is unchanged (repos: 1, evidence: google-deepmind/dm_control)
- subepisode-reference-precompute — Prebuild target trajectories and command signals as arrays at reset and only look them up in steps (repos: 1, evidence: upb-lea/gym-electric-motor)
- vecnormalize-stats-persist — If normalization statistics are not saved with the model, resume and eval results differ. (repos: 1, evidence: DLR-RM/rl-baselines3-zoo)
- vectorized-goal-reward-relabel — In HER, swap goals for a whole replay batch and recompute rewards at once (no sim rerun) (repos: 1, evidence: Farama-Foundation/Gymnasium-Robotics)

### verification (6)
- peak-relative-tolerance — Compare mixed-magnitude arrays like observation vectors by error relative to the array max to avoid relative-error blowup near zero (repos: 2, evidence: EL4CTEO/fast-anything)
- anti-cheat-port-checks — Statically prevent agent-written kernels from embedding recorded reward tables or secretly calling the original Python (repos: 1, evidence: erkamyaman/rust-anything)
- compile-time-conformance-check — Validate training env state/observation schema contracts at compile time without runtime branches, leaving only pure memory stores on the normal … (repos: 1, evidence: e271828e/Redstone.jl)
- derivative-check-utility — Automate finite-difference checks during development for hand-written analytic gradients (reward and dynamics derivatives). (repos: 1, evidence: PatWie/CppNumericalSolvers)
- graph-address-census — Force training/env-reset code using graph capture to write only in place via address inspection. (repos: 1, evidence: KellerJordan/modded-nanogpt)
- reduction-order-nondeterminism — Reduce rewards/losses with a fixed-order tree and fp32 accumulation; a prerequisite for reproducibility tests (repos: 1, evidence: gpu-mode/lectures)

### postprocessing-reduction (5)
- gpu-batched-rendering — In pixel-observation RL, finish render→observation tensors on GPU (repos: 1, evidence: haosulab/ManiSkill)
- step-continuation-skip-stage — Share forward kinematics/sensor computation for RL observations with the next step to remove duplication. (repos: 1, evidence: google-deepmind/mujoco)
- inference-mode-eval — Accumulate eval episode stats in GPU tensors and read once at the end. (repos: 1, evidence: google-deepmind/mujoco_playground)
- persistent-output-buffers — Fixed-address observation buffers plug directly into CUDA graph capture and policy input, no per-step tensor allocation (repos: 1, evidence: google-deepmind/mujoco_playground)
- version-stamped-derived-cache — Lazily invalidate rarely changing source-derived values such as normalization stats or derived observations with a global version counter (repos: 1, evidence: gaphor/gaphor)

### codegen (3)
- codegen-from-model — Define rewards/dynamics once in JAX and generate CUDA kernels from them to avoid hand-porting errors. (repos: 17, evidence: ECLIPSE-AI4Science/gradsolve)
- compiled-hotspot-with-python-fallback — Keep both a native version and a reference Python version of a training environment's hot functions (reward, collision), select by … (repos: 1, evidence: the-dual-space/pymoo)
- expression-dag-to-flat-tape — For environments that write rewards, observations and dynamics as symbolic expressions, lower them to a flat tape (or CUDA kernel) … (repos: 1, evidence: pybamm-team/PyBaMM)

### diagnose (3)
- roofline-analysis — Count bytes/ops of env and reward kernels to decide which memory level is the ceiling (repos: 6, evidence: deepseek-ai/FlashMLA)
- async-activity-buffer-tracing — Even when building your own instrumentation, accumulate events in a ring buffer and drain outside the step to minimize observation … (repos: 1, evidence: pytorch/kineto)
- cpu-gpu-correlation-linking — Wrapping with a module name (record_function) lets you read 'how many ms the reward computation takes on the GPU' directly (repos: 1, evidence: pytorch/kineto)

### thread-sync-reduction (3)
- materialize-then-reduce-over-atomics — When there are few output slots and hundreds of thousands of contributing threads (reward sums, loss aggregation), an intermediate buffer … (repos: 1, evidence: leggedrobotics/foci)
- monotonic-event-counter-deps — When turning a GPU-resident multi-step loop into a persistent kernel, replace inter-stage barriers with a monotonic counter based on the … (repos: 1, evidence: mirage-project/mirage)
- cub-block-primitives — Per-environment sort, top-k and scan (prioritized replay, reward ranking) with block primitives (repos: 1, evidence: NVIDIA/accelerated-computing-hub)

### kernel-fusion (2)
- elementwise-chain-fusion — Fuse regions where normalization + positional encoding + layout transform are adjacent (repos: 3, evidence: AI-Hypercomputer/maxdiffusion)
- mingru-fused-scan — In recurrent policies, use minGRU, whose gates depend only on the input, instead of LSTM, and train with a single … (repos: 1, evidence: PufferAI/PufferLib)

### measurement (2)
- l2-flush-before-timing — In env-step and reward kernel benchmarks, measure both cold and hot and use the one matching the real loop (repos: 3, evidence: NVIDIA/nvbench)
- noise-convergence-stopping — Time training-step benchmarks 'until noise converges' instead of a fixed iteration count to get both time and confidence (repos: 1, evidence: NVIDIA/nvbench)

### convergence-control (1)
- physical-sanity-early-abort — Monitor physical limit (velocity, energy) violations in sim rollouts to cut diverging episodes early and keep them out of the … (repos: 1, evidence: OwenTWebb/slipstream)

### data-pipeline (1)
- low-discrepancy-collocation — Draw reset initial conditions and domain randomization from low-discrepancy sequences instead of pseudorandom ones to cover the space evenly with … (repos: 1, evidence: lululxvi/deepxde)

### divergence (1)
- mask-instead-of-branch — Use where for conditional signals in batched environments (repos: 9, evidence: RobertTLange/gymnax)

### kernel-structure (1)
- hoist-invariant-precompute — Compute geometry and constant quantities once at reset and store as fixed-size tuples; the step kernel only reads. (repos: 6, evidence: camUrban/PteraSoftware)

### model-reduction (1)
- pseudo-lidar-analytic — Approximate observation sensors with a geometric formula instead of exact ray casting to cut step cost (fixed-size observations) (repos: 1, evidence: PKU-Alignment/safety-gymnasium)

### multi-device (1)
- running-stats-delta-merge — Use delta merging when syncing normalizers in multi-GPU PPO (repos: 1, evidence: Denys88/rl_games)

### precision (1)
- bf16-obs-storage — Halves the rollout buffer and H2D transfer volume; expand with a cast kernel if training precision is fp32 (repos: 1, evidence: PufferAI/PufferLib)

### vectorization (1)
- vmap-batching — Written as pure functional state transitions, the whole rollout can be compiled with vmap, jit and scan. (repos: 15, evidence: ImperialCollegeLondon/FENIAX)
