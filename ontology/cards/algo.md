# card: algo

Computes advantages and returns (GAE), prepares minibatches, evaluates RL losses and gradients, and applies optimizer updates. Time goes to global-memory passes over rollout and parameter buffers, time-axis recurrences when T is long, and launch overhead across epochs and minibatches.

## Design decisions

### Recurrence and scan shape
Use one thread per environment for wide batches and parallel prefix scans when sequence length T dominates.
- `triton-gae-kernel` — Use when n_env fills the GPU and one thread per env walks T backward in registers.
- `decoupled-lookback-scan` — Use when T is long and n_env is small so time-axis parallelism is needed to fill SMs.
- `prefix-scan-vectorization` — Use when discounted returns or linear recurrences stream contiguous vectorized time slices.

### Optimizer and gradient fusion
Fuse clipping, scaling, and parameter updates into one device kernel controlled by device-resident scalars.
- `branchless-emit-mask-accumulation` — Use when accumulating gradients across microbatches inside a captured CUDA graph with device-side masks.
- `loss-spike-skip-update` — Use when guarding parameter updates on non-finite or spiking losses via a device mask.
- `gram-prescale-skip-iteration` — Use when the reference uses Muon Newton-Schulz orthogonalization and prescaling trims an iteration cleanly.

### Precision and reductions
Accumulate global norms and scalar losses in fp32 or fp64 with a fixed merge order for deterministic parity.
- `fp64-accumulator-fp32-terms` — Use when summing large batches of losses or gradient norms drifts in fp32.
- `single-pass-grid-reduction-ticket` — Use when global gradient-norm or advantage-stats reductions are launch-bound as two kernels.

### Replay and minibatch RNG
Keep replay storage inside the device arena and derive minibatch indices from contract RNG sites.
- `jax-ring-replay-buffer` — Use when an off-policy algorithm stores transitions in a fixed-capacity SoA ring in device memory.
- `next-obs-dedup-replay` — Use when consecutive transitions share next_obs and one contiguous ring halves replay bytes.
- `stratified-resampling` — Use when prioritized or particle-based sampling runs on GPU using injected or Philox draws.

### Launch shape (B5)
Keep minibatch updates wide enough to fill full waves and reuse low-precision parameter copies across microbatches.
- `split-k-stream-k` — Use when small minibatch reductions or updates leave SM wave tails idle.
- `fp8-weight-cast-cache-microbatch` — Use when low-precision weights are reused across multiple microbatches before the optimizer step.

## Built in
Skeleton: SoA buffers (`soa_buffers`), upfront arena (`arena_once`), captured graph (`single_graph`). Parts: fused AdamW (`fused_adamw`), Muon (`muon`), PPO loss (`ppo_loss`), GAE (`gae`), discounted scan (`scan`), deterministic reductions (`reduce`), Philox RNG (`philox`).

## More
`tfa onto search "fused PPO loss GAE backward scan"` for everything else; `tfa card algo --all` for all 149 ids.

## Reference (149 techniques)

### training-loop (31)
- residual-adaptive-resampling — Applies as is to curricula that keep high-loss (failure-rate) initial conditions and scenarios in the training pool and redraw the … (repos: 3, evidence: PINNeAPPle-Labs/PINNeAPPle)
- batch-seqlen-schedule — Many steps with small batches and short context early, grow later to reduce gradient noise. (repos: 2, evidence: KellerJordan/modded-nanogpt)
- causal-time-weighting — In long-horizon prediction (world model, rollout loss), weight so earlier time steps are fit first. (repos: 1, evidence: PINNeAPPle-Labs/PINNeAPPle)
- decoupled-ppo-objective — Handle off-policy data from async/partial rollouts by splitting clipping reference (proximal policy) and IS correction (behavior policy) (repos: 1, evidence: areal-project/AReaL)
- in-process-elastic-retry — Save compile time on failure recovery (repos: 1, evidence: ref/google)
- loss-based-selective-backprop — Skip backprop for easy samples. (repos: 1, evidence: mosaicml/composer)
- policy-lag-mask — With async collection, record the policy version in samples and mask by a lag cap (repos: 1, evidence: alex-petrenko/sample-factory)
- proximal-logp-version-interpolation — Skip the separate per-step proximal-policy forward pass in off-policy PPO (repos: 1, evidence: areal-project/AReaL)
- relative-loss-balancing — Automatically adjust RL policy, value, entropy and auxiliary loss weights by relative decrease rate without extra backward passes. (repos: 1, evidence: PINNeAPPle-Labs/PINNeAPPle)
- restart-before-spike-skip-batches — Response to instability (repos: 1, evidence: ref/google)
- reuse-linesearch-evaluation — When objective evaluation is expensive (sim rollouts), cache the already computed value and gradient in the state to avoid re-evaluation. (repos: 1, evidence: PatWie/CppNumericalSolvers)
- rollout-length-curriculum — When doing RL with a learned sim/world model, train with multi-step rollout losses to reduce compounding model error. (repos: 1, evidence: clementdumeril/WingJEPA)
- sparse-teacher-logit-distillation — Cut distillation storage and transfer cost for large-vocabulary models (repos: 1, evidence: ref/google)
- branchless-emit-mask-accumulation — One compiled graph handles accumulate/apply with no per-step recompilation or host branching. (repos: 1, evidence: google-deepmind/optax)
- chunked-cosim-steps — In RL with an external binary sim, reduce process round trips via action repeat / K-step bundles (repos: 1, evidence: LeonardoAVONI/WingLoop)
- generation-reuse-steps-per-generation — Amortize generation cost by running multiple grad accumulations/epochs per expensive rollout (repos: 1, evidence: huggingface/trl)
- gradient-norm-loss-balancing — Automatically balance the scale imbalance of RL auxiliary and multi-objective losses by gradient norm (repos: 1, evidence: PINA-org/PINA)
- jittered-collocation-sampling — Keep the sample count small without overfitting to a fixed grid (same as jittering the initial-condition pool) (repos: 1, evidence: NeuroDiffGym/neurodiffeq)
- paused-lockstep-multistep — Get deterministic step boundaries even in high-fidelity envs with autopilot SITL, guaranteeing RL action-observation alignment. (repos: 1, evidence: JacopoPan/aerial-autonomy-stack)
- prepare-feedback-split — In policy/MPC loops, precompute observation-independent work at the end of the previous step to cut observation-to-action latency. (repos: 1, evidence: acados/acados)
- reset-from-buffer — Start surrogate-model rollouts from actually visited states to avoid model-extrapolation regions. (repos: 1, evidence: nzolman/sindy-rl)
- retrospective-best-checkpoint — RL performance oscillates, so keep the best N and select post hoc via deterministic head-to-head matches. (repos: 1, evidence: google-research/tuning_playbook)
- rl-generation-pause-weight-sync — In async RL, swap only the policy weights without taking the inference server down, eliminating restart cost (repos: 1, evidence: ModelTC/LightLLM)
- rtf-zero-unthrottled — Make sure real-time sync (sleep) is off during training (repos: 1, evidence: gazebosim/gz-sim)
- sim-clock-scaling — When collecting RL data with a real-time-coupled sim, raise the clock multiplier but use a fixed-dt stepped clock (lockstep) to … (repos: 1, evidence: microsoft/AirSim)
- skip-already-evaluated — In evolutionary policy search, save sim calls by not re-evaluating surviving parents (a separate re-evaluation policy if noise is large). (repos: 1, evidence: the-dual-space/pymoo)
- skip-trivial-hooks — In plugin/callback-structured envs, prefilter default no-op callbacks to cut calls per step (repos: 1, evidence: google-deepmind/dm_control)
- steppable-clock-lockstep — RL training uses the steppable clock for deterministic lockstep; real time only for demos (repos: 1, evidence: iamaisim/ProjectAirSim)
- streaming-minibatch-rl-train — Remove learner idle time in LLM RL with long rollout-length tails. (repos: 1, evidence: thinking-machines-lab/tinker-cookbook)
- train-inference-mismatch-is-correction — Suppress bias even when rollouts run on a fast engine (quantized, different kernels) (repos: 1, evidence: huggingface/trl)
- unchecked-fast-path-ops — Call only the verified fast path for loss computation inside the training loop (repos: 1, evidence: PINA-org/PINA)

### optimizer-design (26)
- aux-loss-free-bias-balancing — Move load balancing out of the loss (bias updates) so an auxiliary loss does not hurt performance. (repos: 3, evidence: deepseek-ai/DeepSeek-V3)
- hybrid-optimizer-param-groups — Run two rules in one optimizer to keep a single step() call; Muon only for hidden layers of policy/value nets, … (repos: 3, evidence: KellerJordan/Muon)
- update-rms-shape-scaling — Built-in muP-style correction that reduces lr retuning when widening the model. (repos: 3, evidence: KellerJordan/Muon)
- gram-prescale-skip-iteration — Cut NS to 4 iterations. (repos: 2, evidence: microsoft/dion)
- schedule-free-averaging — In RL/continual learning where total length is hard to fix, get an x that is good whenever you stop, removing … (repos: 2, evidence: facebookresearch/schedule_free)
- amortized-preconditioner-refresh — With second-order/matrix optimizers, amortize preconditioner compute relative to forward/backward cost. (repos: 1, evidence: facebookresearch/optimizers)
- blocked-preconditioner-max-dim — Group preconditioning of huge layers into fixed-size blocks for predictable compute and memory. (repos: 1, evidence: facebookresearch/optimizers)
- gradient-lowrank-projection — Use when full-parameter training is needed but Adam state memory is insufficient (repos: 1, evidence: jiaweizzhao/GaLore)
- grpo-group-baseline — Remove critic memory and training in LLM and other multi-sample-capable RL. (repos: 1, evidence: ref/deepseek)
- learning-rate-grafting — Keep the existing Adam lr schedule and get only the Shampoo direction — minimal hyperparameter re-search. (repos: 1, evidence: facebookresearch/optimizers)
- rl-keep-routing-and-sampling-mask — Reduce off-policy error from rollout-engine and training-engine mismatch. (repos: 1, evidence: ref/deepseek)
- submatrix-selection-error-feedback — Cuts communication and orthogonalization cost by the fraction (default 0.25). The larger the model, the smaller the quality loss (README). (repos: 1, evidence: microsoft/dion)
- symmetric-ppo-clip — Keeps the lower bound from going negative even with large clip values (repos: 1, evidence: alex-petrenko/sample-factory)
- unit-norm-weight-projection — Prevent weight-norm blowup in large-batch, high-update-ratio SAC to allow larger learning rates (repos: 1, evidence: Denys88/rl_games)
- cautious-update-mask — Reduce oscillation by damping components where momentum pushes against the current gradient (can be added to any momentum optimizer). (repos: 1, evidence: lucidrains/lion-pytorch)
- cispo-clip-is-weight — Prevents the problem of low-probability reflection tokens being clipped away. (repos: 1, evidence: ref/minimax)
- factored-second-moment-adafactor — Optimizer state memory O(n+m) (repos: 1, evidence: google-research/t5x)
- global-batch-load-balance-loss — Balance without preventing expert specialization. (repos: 1, evidence: ref/alibaba)
- gspo-sequence-level-ratio — Skip recomputing log-probabilities in the training engine to shorten the RL iteration time. (repos: 1, evidence: ref/alibaba)
- lamb-large-batch-fewer-bubbles — Scale the batch in settings with large PP bubbles. (repos: 1, evidence: ref/bytedance)
- online-weight-averaging — Get a good checkpoint from averaged weights even without lr decay - an external-averaging version of Schedule-Free. (repos: 1, evidence: mlfoundations/open_lm)
- qk-clip-per-head — Removes restarts and rollbacks from logit blow-up in large training with Muon. (repos: 1, evidence: ref/moonshot)
- risk-seeking-elite-policy-gradient — In search-type RL that looks for one optimum (design, expression search), use only top-quantile samples to cut gradient variance and … (repos: 1, evidence: WassimTenachi/PhySO)
- rslora-rank-stable-scaling — Reduces learning-rate re-search when sweeping ranks (repos: 1, evidence: huggingface/peft)
- sign-momentum-update — Half the optimizer state memory of Adam and less update bandwidth. For large-batch language/vision pretraining. (repos: 1, evidence: lucidrains/lion-pytorch)
- zero-init-readout — As width grows the initial output must approach 0 to match the muP limit - consistent with zero-initializing the policy … (repos: 1, evidence: microsoft/mup)

### gradient-based (21)
- adaptive-penalty-update — Put constraint violations in as a loss in learning-based optimization and safe RL. (repos: 2, evidence: stack-of-tasks/pinocchio)
- pem-kalman-residual-sysid — When fitting dynamics to real flight data, stabilize convergence by using the observer-corrected 1-step prediction error as loss instead of … (repos: 2, evidence: JuliaControl/ControlSystemIdentification.jl)
- constant-opt-probability — When mixing structure search with continuous parameter fine-tuning, run costly inner optimization stochastically and briefly. (repos: 1, evidence: astroautomata/PySR)
- multi-round-lbfgs-resample — Use a fresh batch each round in the second-order finishing stage and limit curvature-buffer memory to one round. (repos: 1, evidence: PINNeAPPle-Labs/PINNeAPPle)
- panoc-lbfgs-forward-backward — Projected gradient + quasi-Newton acceleration for policy-parameter/action optimization with box/ball constraints (e.g. inside sample-based MPC). (repos: 1, evidence: alphaville/optimization-engine)
- preconditioned-two-loop-center — When using a diagonal scale in a quasi-Newton update, put it only in the initial approximation. (repos: 1, evidence: PatWie/CppNumericalSolvers)
- relative-curvature-guard — When fitting policy/system-identification parameters with L-BFGS, make the curvature check a scale-invariant relative criterion. (repos: 1, evidence: PatWie/CppNumericalSolvers)
- self-scaled-quasi-newton — In the finishing stage of small PINNs, system identification and policy distillation, lower the loss by several more orders of … (repos: 1, evidence: PINNeAPPle-Labs/PINNeAPPle)
- analytic-gradient-for-scipy — Cut iteration counts with analytic gradients instead of finite differences. (repos: 1, evidence: nasa/SROMPy)
- batched-lbfgs-free-constants — Truncate the inner optimization (constant fitting) to a fixed small number of steps to protect outer-search throughput. (repos: 1, evidence: WassimTenachi/PhySO)
- gradient-guided-sampling — Instead of retraining the generator per target condition, pull samples with a differentiable constraint loss at sampling time. (repos: 1, evidence: kfxw/DiffGeo)
- lm-unconstrained-first-qp-fallback — LM implementation pattern for bounded sim-parameter estimation (sim-to-real calibration) (repos: 1, evidence: PineTreeLabs/archimedes)
- multistart-acq-optimization — For HPO acquisition functions (cheap but multimodal), pick good starts with a vectorized random scan and refine with local optimization. (repos: 1, evidence: bayesian-optimization/BayesianOptimization)
- multistart-constant-fit — In non-convex parameter fitting (system identification, reward models), lower local-minimum risk with one warm start + a few random restarts. (repos: 1, evidence: nasa/pysips)
- nonmonotone-linesearch — Not requiring strict monotone decrease on noisy objectives means fewer clipped steps and faster convergence (repos: 1, evidence: Simple-Robotics/aligator)
- nystrom-pcg-newton — When the loss landscape is ill-conditioned as in PINNs, low-rank Nyström preconditioning makes second-order methods affordable. (repos: 1, evidence: lululxvi/deepxde)
- parallel-linesearch-rollouts — Evaluate step candidates in parallel instead of sequential backtracking to cut wall-clock time. (repos: 1, evidence: google-deepmind/mujoco_mpc)
- screen-then-polish-multistart — In HPO, stage 1 filters many with short training (cheap evaluation) and stage 2 trains only a few for long. (repos: 1, evidence: the-dual-space/pysurrogate)
- smooth-max-min-approximation — Use when putting max/min/clip of rewards, constraints and physics models into differentiable sims or gradient-based optimization (repos: 1, evidence: turbo-sim/turboflow)
- smooth-penalty-mellowmax — Use a smooth approximation instead of ReLU for constraint penalties in training losses, compatible with second-order methods. (repos: 1, evidence: LSDOlab/lsdo_geo)
- variable-projection-lm — For system identification mixing linear coefficients and nonlinear parameters, eliminate the linear part in closed form and optimize only the … (repos: 1, evidence: PyDMD/PyDMD)

### hyperparameter-optimization (18)
- space-filling-initial-design — Set the explore/exploit ratio by rule once the training-trial budget N is fixed. (repos: 3, evidence: facebook/Ax)
- tpe-density-ratio-sampling — Set defaults of search algorithms with TPE over a suite of benchmark problems. (repos: 2, evidence: astroautomata/PySR)
- vmap-over-seeds-hparams — Train an entire evolutionary/random-search HPO population in one jit call (repos: 2, evidence: keraJLi/rejax)
- amortize-model-selection — Do meta-decisions during training (re-selecting models and settings) only periodically, not every step, and refit with fixed settings in between. (repos: 1, evidence: the-dual-space/pysamoo)
- latency-gated-model-size-search — For competitions/real-time control with inference time limits, apply a latency gate first and search sizes within it. (repos: 1, evidence: gyuLee21/2026_AI_Pilot_Challenge-1st_Solution)
- async-successive-halving-pruning — Workers do not wait for per-stage synchronization so the GPU does not idle, and bad RL settings are cut right … (repos: 1, evidence: optuna/optuna)
- bayesian-autotune-comm-params — Auto-pick communication settings like bucket size by measuring throughput over the first few training steps (repos: 1, evidence: horovod/horovod)
- heartbeat-zombie-trial-recovery — So that dead training jobs on preemptible clusters do not stay RUNNING and distort the constant liar. (repos: 1, evidence: optuna/optuna)
- learning-curve-percentile-early-stopping — Periodically report RL eval curves and cut the bottom half of configs at the same step, giving freed GPUs to … (repos: 1, evidence: facebook/Ax)
- log-reparam-search-space — Search discount and λ, which are sensitive near 1, on a 1-x log scale and batch size by exponent to … (repos: 1, evidence: DLR-RM/rl-baselines3-zoo)
- median-stopping-pruner — Cut an RL evaluation whose goal is the mean over several seeds and scenarios midway if the setting is already … (repos: 1, evidence: optuna/optuna)
- multi-fidelity-successive-halving — In RL/ML hyperparameter search set budget = training steps; with eta=3 only 1/3 advance to the next budget each stage, … (repos: 1, evidence: automl/SMAC3)
- multi-round-increasing-step-tuning — If one trial takes hours, filter architecture/reward candidates with short trials and run only the final 2-3 long. (repos: 1, evidence: google-research/tuning_playbook)
- mup-width-hparam-transfer — When scaling up policy-network and world-model size, do not repeat HPO on the large model - reuse the lr and … (repos: 1, evidence: microsoft/mup)
- optuna-pruned-hpo — In RL hyperparameter search, cut weak trials via mid-learning-curve evaluation to see more configs on the same budget. (repos: 1, evidence: DLR-RM/rl-baselines3-zoo)
- population-based-training — Run several trainings at once and replace poorly performing trials with perturbed weights and settings of good trials. (repos: 1, evidence: nzolman/sindy-rl)
- quasi-random-exploration-search — When fanning reward coefficients and lr sets across many GPUs, no ordering dependency so all can launch at once. (repos: 1, evidence: google-research/tuning_playbook)
- racing-intensification — When comparing noisy RL training results, drop bad configs after one seed and double seeds only for promising ones. (repos: 1, evidence: automl/SMAC3)

### surrogate-optimization (11)
- surrogate-archive-cap-clustering — When GP-based HPO runs long, cap the observation count with cluster representatives + the current best to fix per-iteration cost. (repos: 1, evidence: the-dual-space/pysamoo)
- surrogate-assisted-infill — Before expensive training runs (HPO trials, sim evaluations), filter candidates with a surrogate to cut the number of real runs. (repos: 1, evidence: the-dual-space/pysamoo)
- candidate-subsampling-acquisition — In high-dimensional HPO, cap proposal cost by restricting acquisition maximization to a candidate subsample. (repos: 1, evidence: gfo-project/Gradient-Free-Optimizers)
- cost-aware-adaptive-refinement — When building surrogates that mix fidelity levels with different evaluation costs, evaluate first where 'error reduction per unit cost' is … (repos: 1, evidence: sandialabs/pyapprox)
- hidden-constraint-pov — Pre-filter training configs (HPO) that end in divergence/NaN with a classifier to save GPU time. (repos: 1, evidence: jbussemaker/SBArchOpt)
- log-scaled-cost-transform — Log-scale objectives spanning orders of magnitude, like loss or training time, so the surrogate resolves good regions finely. (repos: 1, evidence: automl/SMAC3)
- multi-fidelity-kriging — Build a surrogate by mixing many results from short training/coarse sims (low fidelity) with a few from long training (high … (repos: 1, evidence: SMTorg/smt)
- surrogate-inner-generations — In expensive sim-based HPO and design search, run ml_evals generations in advance on the surrogate and do the real evaluation … (repos: 1, evidence: nasa/GlennOPT)
- surrogate-rank-gate — In HPO where one evaluation is one training run, train only part of the population for real and rank the … (repos: 1, evidence: CMA-ES/pycma)
- surrogate-retrain-amortization — When evaluations are cheap and surrogate training becomes the bottleneck, lengthen the retraining interval to amortize proposal cost. (repos: 1, evidence: automl/SMAC3)
- weak-greedy-error-estimator — Cut the sample count by generating surrogate training data (high-fidelity solutions) only at the parameters with the largest error. (repos: 1, evidence: pymor/pymor)

### gradient-free (10)
- constant-liar-batch — When running training jobs on several GPUs concurrently, insert fake objective values at in-flight points so the same point is … (repos: 2, evidence: bayesian-optimization/BayesianOptimization)
- global-then-local-optimization — Derivative-free PID gain search on a weighted cost of frequency-domain metrics (sensitivity, bandwidth) — same two-stage structure works for reward-weight … (repos: 1, evidence: e271828e/Flight.jl)
- fisher-information-experiment-design — When collecting real-hardware or costly sim data, choose maneuvers by information content to identify parameters with fewer tests. (repos: 1, evidence: alphabench/aeroid)
- inertia-schedule-profiles — Evolutionary-search HPO exposes the explore-to-converge transition speed as profiles to fit the budget. (repos: 1, evidence: jxjo/Xoptfoil2)
- interleaved-random-configs — In HPO loops explore a fixed share (e.g. 20%) with random configs to avoid getting trapped by surrogate bias. (repos: 1, evidence: automl/SMAC3)
- mirrored-sampling — In OpenAI-ES-style policy search, symmetric perturbation pairs reduce gradient estimate variance at the same evaluation count. (repos: 1, evidence: CMA-ES/pycma)
- restart-increasing-population — For policy/config search over multimodal reward landscapes, try fast convergence with a small population and restart with a larger one … (repos: 1, evidence: CMA-ES/pycma)
- speculative-parallel-eval-cancel — In expensive sim-based hyperparameter and design search, evaluating next-step candidates in parallel in advance and cancelling the rest after the … (repos: 1, evidence: openrocket/openrocket)
- spsa-single-perturbation-gradient — For expensive high-dimensional hyperparameter/reward-coefficient tuning, get a direction from 2 evals instead of finite differences (2N). (repos: 1, evidence: idaholab/raven)
- tempered-smc-annealing — A way to move the population without early collapse by raising the likelihood weight slowly in multimodal search spaces (expression … (repos: 1, evidence: nasa/pysips)

### memory-saving (5)
- buffer-donation — Remove double state memory (repos: 3, evidence: google/brax)
- next-obs-dedup-replay — Nearly halves replay memory for image observations. (repos: 1, evidence: DLR-RM/stable-baselines3)
- interpolate-instead-of-store — Reinterpret a single parameter buffer via mode switch to hold averaged weights without an extra buffer. (repos: 1, evidence: facebookresearch/schedule_free)
- row-batched-dense-assembly — Compute pairwise interaction (N²) matrices in row blocks to limit GPU/CPU memory peaks. (repos: 1, evidence: LSDOlab/VortexAD)
- storage-folding-ring-buffer — Buffers needing only the last k items (timestep stencils, n-step returns, frame stacks) use a k-slot ring buffer instead of … (repos: 1, evidence: halide/Halide)

### multi-objective (4)
- nsga2-dedup-front-cap — In multi-objective evolutionary search (e.g., reward-term weights), remove cloned individuals and limit the first-front share to keep search diversity. (repos: 1, evidence: sandialabs/oso-airfoils)
- tolerance-dominance-filter — When storing/comparing multi-objective HPO results (Pareto sets), drop duplicates within tolerance and sort by rounded keys. (repos: 1, evidence: jump-dev/MultiObjectiveAlgorithms.jl)
- ensemble-acq-pareto-batch — When running n training jobs concurrently, pick n from the EI·LCB·PoI Pareto set to mix exploration and exploitation. (repos: 1, evidence: jbussemaker/SBArchOpt)
- nsga2-pareto — Generate Pareto candidates with NSGA-II when picking multi-objective designs with discrete choices (reward weights, hardware configs) before training (repos: 1, evidence: jbussemaker/GNC-SysML-v2-Demo)

### thread-sync-reduction (4)
- loss-spike-skip-update — Conditional updates as device tensor masks; same trick for RL early-stop and clipping decisions. (repos: 2, evidence: karpathy/llm.c)
- decoupled-lookback-scan — Accumulation like GAE and returns, and variable-length stream compaction, in 1 pass instead of 2 - reads n and writes … (repos: 1, evidence: NVIDIA/cccl)
- lagged-metric-logging — In both JAX and PyTorch, log one step late so the device runs ahead. (repos: 1, evidence: AI-Hypercomputer/maxtext)
- single-pass-grid-reduction-ticket — Finish gradient-norm and loss sums in one kernel to reduce launches and syncs (repos: 1, evidence: NVIDIA/cuda-samples)

### verification (4)
- deterministic-reduction — Make loss and statistics reductions deterministic to enable run-to-run bit comparison and regression tests (repos: 3, evidence: karpathy/llm.c)
- held-out-replay-cases — Withhold part of the validation inputs so the agent cannot special-case the kernel to recorded values (repos: 2, evidence: EL4CTEO/fast-anything)
- recorded-call-replay-parity — Sample env step calls during a real training run and use them as validation inputs for a new kernel (repos: 2, evidence: EL4CTEO/fast-anything)
- large-paired-result-audit — After speed changes, audit result identity (including iteration counts) on a large set of paired inputs. (repos: 1, evidence: dietmarwo/SQP-craft)

### algo-selection (2)
- backend-priority-dispatch — Keep multiple kernels in training code, auto-select by condition checks + priority, and record rejection reasons for diagnosis (repos: 2, evidence: thu-ml/SageAttention)
- stratified-resampling — Low-variance resampling in prioritized replay and PBT selection (repos: 1, evidence: nasa/SMCPy)

### launch-sync (2)
- throttled-host-logging — In PPO/supervised loops, do not .item() the loss log every step - read it every N steps to cut CPU-GPU … (repos: 2, evidence: meco-group/campd)
- multi-tensor-apply — For models with hundreds of parameter tensors, use multi-tensor launches for the optimizer instead of per-tensor kernels. (repos: 1, evidence: deepspeedai/DeepSpeed)

### measurement (2)
- goodput-badput-accounting — Look beyond step time at training fraction of wall clock including compile, eval and checkpointing. (repos: 1, evidence: AI-Hypercomputer/maxtext)
- record-replay-telemetry — Keep GPU-usage records of training runs and compare before and after config changes on the same metrics. (repos: 1, evidence: shanselman/gputaskman)

### precision (2)
- eigenvalue-shift-regularization — Prevent NaN/Inf in second-order optimizers and covariance inverses. (repos: 1, evidence: facebookresearch/optimizers)
- fp64-accumulator-fp32-terms — When feeding losses/gradients built from GPU atomic sums into deterministic optimizers (line search, BFGS), promote only the accumulator to FP64 … (repos: 1, evidence: leggedrobotics/foci)

### differentiation (1)
- hvp-forward-cache — In CG/Newton-type optimizers (TRPO natural gradient etc.) that call HVP many times at the same point, trace forward only once. (repos: 1, evidence: HIPS/autograd)

### jit-compilation (1)
- device-tensor-hyperparams — Hot-reload lr by swapping only the state dict value. (repos: 2, evidence: microsoft/dion)

### kernel-fusion (1)
- triton-gae-kernel — GAE goes from H kernel launches per step to 1 - removes pre-update latency in GPU-sim PPO (repos: 1, evidence: Denys88/rl_games)

### memory-layout (1)
- jax-ring-replay-buffer — Put even the replay of off-policy algorithms inside jit to remove host round trips (repos: 1, evidence: keraJLi/rejax)

### parallelism-data (1)
- ensemble-vmap-training — Do not run several small networks (policy and value networks with different seeds) separately - bundle them with vmap to … (repos: 1, evidence: sandialabs/pancax)

### preprocessing-reduction (1)
- fp8-weight-cast-cache-microbatch — In gradient accumulation and multi-minibatch epochs (PPO), convert unchanged weights only once (repos: 1, evidence: NVIDIA/TransformerEngine)

### vectorization (1)
- prefix-scan-vectorization — Turn associative sequential updates (discounted cumulative reward, part of GAE) into accumulate/associative_scan. (repos: 1, evidence: the-dual-space/pysampling)
