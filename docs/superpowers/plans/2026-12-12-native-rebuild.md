# Native Rebuild (v1: RL + Sim) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the fast-train-anything plugin the ability to take any Python RL+sim training codebase as a reference and, with zero user questions, rebuild it as a Rust-host + CUDA-C++ native program that beats the framework version, verified automatically.

**Architecture:** Three layers. (1) `native/` — pre-verified base parts (Rust crate `fta-core` + CUDA kernels) that every generated project vendors. (2) Harness `tfa` new subcommands — `dissect`, `sol`, `native new`, `verify`, `train-eq`, `bisect` — exposed as MCP tools. (3) Skill docs that drive the agent: dissect → baseline (record speed + truth once) → sol → design (writes the **contract**) → 7 parallel module agents build against the contract → one integrated measure+verify → repair only on failure.

**Tech Stack:** Rust 2021 (cargo), cudarc 0.17 (driver API, NVRTC not used; kernels precompiled), CUDA C++ via nvcc in `build.rs` (CUDA 13.4 present), cuBLASLt, CUB; Python 3 + numpy for reference-side recording (existing `harness/shim/tfa_shim.py`); safetensors format for tensor exchange.

**Spec:** `docs/superpowers/specs/2026-12-12-native-rebuild-design.md`

## Global Constraints

- Output of the skill lives in `<user project>/native/` (Cargo workspace); the reference code is never modified.
- No PyTorch/JAX/TF and no external physics engine (MuJoCo, Isaac, Box2D, Brax) in generated code — everything is rewritten. Vendor libs allowed: cuBLAS/cuBLASLt/cuDNN/CUB/CUTLASS.
- Zero user questions in the skill flow. Measurement exactly twice: baseline once, final once. Repair only on failure.
- Default numerics: bf16 compute, fp32 accumulate and master weights; sim state fp32 unless the dissect spec marks fp64 required.
- Tolerances (reuse `harness/src/numerics.rs`): fp64 1e-12, fp32 1e-6 / 4 ULP, bf16/fp16 1e-2, ints exact.
- Every optimization in generated code is switchable by a named flag (`FTA_OFF=<flag>[,<flag>]` env or cargo feature) for `tfa bisect`.
- Host syncs in the step loop: 0 (enforced by `guard` in debug builds). Allocations in the step loop: 0.
- Target first: Windows 11, RTX 5070 Ti sm_120, 16 GB. Compile for `sm_80;sm_89;sm_90;sm_120`. Linux must build in CI.
- **GPU is currently in use by the user's kart RL job** (`kart_ppo_absorb.exe`). Tests that need the GPU are tagged `#[ignore = "gpu"]` / `-m gpu` and run only with `FTA_GPU_TESTS=1`; every task must also have CPU-checkable tests (CUDA kernels get a CPU reference implementation in Rust used by the tests).
- Commit identity: existing repo identity; no co-author lines.
- Skill/tool text in English; user-facing reports in Korean per user preference only where the skill prints to the user.

## Review Focus

1. Reference uses RNG in many places (numpy, torch, env reset) → recorded draws must be injected so L1/L2 compare deterministically; if a draw site is missed, verify must say *which* site, not just "mismatch". (Task 6, Task 8)
2. Chaotic sim (contacts) diverges after K steps even when correct → L2 must stop exact comparison at the divergence horizon measured on the reference itself (reference vs reference with 1-ulp perturbed state) and switch to distribution checks. (Task 8)
3. Episode ends at different steps → auto-reset masks must produce identical reset timing on injected RNG; buffers of varying episode length must not misalign GAE. (Task 3, Task 8)
4. Missing toolchain (no nvcc / no GPU / GPU busy) → skill still completes dissect, design, codegen and CPU-reference L1, and reports clearly what could not be measured. (Task 5, Task 10)
5. One module agent violates the contract (wrong layout/stride/dtype) → integration build or contract checker fails with the buffer name and both sides' declarations. (Task 7)

---

### Task 1: `fta-core` foundation — arena, stream/event, CUDA Graph, guard

**Files:**
- Create: `native/Cargo.toml` (workspace), `native/fta-core/Cargo.toml`, `native/fta-core/build.rs`, `native/fta-core/src/lib.rs`, `src/arena.rs`, `src/stream.rs`, `src/graph.rs`, `src/guard.rs`, `native/fta-core/kernels/common.cuh`
- Test: `native/fta-core/tests/foundation.rs`

**Interfaces:**
- Produces:
  - `Arena::new(ctx: &Ctx, bytes: usize) -> Result<Arena>`; `Arena::alloc<T: DType>(&mut self, name: &str, len: usize, align: usize) -> Result<Buf<T>>` — bump allocator, fails after `freeze()`; `Arena::freeze(&mut self)`; `Arena::layout(&self) -> Vec<(String, usize /*offset*/, usize /*bytes*/)>`
  - `Ctx::new(device: usize) -> Result<Ctx>`; `Ctx::stream(&self, name: &str) -> Stream`; `Stream::record(&self) -> Event`; `Stream::wait(&self, e: &Event)`
  - `Graph::capture(stream: &Stream, f: impl FnOnce() -> Result<()>) -> Result<Graph>`; `Graph::launch(&self, stream: &Stream) -> Result<()>`
  - `guard::step_scope() -> StepGuard` — in debug builds counts host syncs (any `Stream::synchronize`, D2H copy) and arena allocs inside scope; `Drop` panics with the call site if either > 0.
  - `build.rs` helper `fta_core_build::compile_cuda(files: &[&str], archs: &[&str])` reused by generated crates.
- [ ] **Step 1: Write failing tests** — `arena_offsets_aligned_and_named` (alloc 3 bufs of 7, 13, 256 f32 with align 256 → offsets 0, 256, 512; layout names match), `arena_alloc_after_freeze_errors`, `guard_panics_on_sync_in_step` (`#[should_panic(expected = "host sync")]`), `graph_replays_kernel` (`#[ignore="gpu"]`: captured `axpy` run 3× gives y = x*3a + y0).
- [ ] **Step 2: Run** `cargo test -p fta-core` → FAIL (types missing).
- [ ] **Step 3: Implement** the listed signatures; Arena is offset bookkeeping over one `cuMemAlloc` (CPU mode: one `Vec<u8>` so CPU tests run).
- [ ] **Step 4: Run** `cargo test -p fta-core` → PASS (gpu test ignored); `FTA_GPU_TESTS=1 cargo test -p fta-core -- --ignored` when GPU free.
- [ ] **Step 5: Commit** `feat(native): fta-core arena, streams, graph capture, step guard`

### Task 2: RNG, reduce/scan, fused MLP, GEMM wrapper

**Files:**
- Create: `native/fta-core/src/rng.rs`, `src/reduce.rs`, `src/mlp.rs`, `src/gemm.rs`, `kernels/philox.cuh`, `kernels/reduce.cu`, `kernels/fused_mlp.cu`
- Test: `native/fta-core/tests/math.rs`

**Interfaces:**
- Consumes: Task 1 `Ctx`, `Stream`, `Buf<T>`, `compile_cuda`.
- Produces:
  - `Philox::new(seed: u64)`; device fn `philox4x32(counter: uint4, key: uint2) -> uint4` in `philox.cuh`; host `Philox::uniform_cpu(&self, stream_id: u64, n: usize) -> Vec<f32>` bit-identical to device.
  - `InjectedRng` : `Buf<f32>` of recorded draws + cursor; same call surface as Philox so generated code switches with flag `rng_injected`.
  - `reduce_sum(stream, x: &Buf<f32>, out: &Buf<f32>, deterministic: bool)`; `scan_discounted(stream, rewards, dones, values, gamma: f32, lam: f32, adv_out, ret_out, n_env: usize, t_len: usize)` (GAE as reverse linear-recurrence parallel scan).
  - `FusedMlp::new(arena, dims: &[usize], act: Act, dtype: DType)`; `forward(stream, x, y, cache)`; `backward(stream, dy, cache, dx, grads)` — whole MLP in one kernel when every hidden dim ≤ 256 (weights in smem/registers), else per-layer cuBLASLt via `gemm.rs`.
  - `gemm_lt(stream, a, b, c, m, n, k, trans_a, trans_b, alpha, beta, epilogue: Epilogue /*None|Bias|BiasRelu|BiasTanh*/)`.
- [ ] **Step 1: Failing tests** — `philox_cpu_matches_known_vector` (Random123 KAT: key (0,0), ctr (0,0,0,0) → 0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8), `gae_scan_matches_cpu_loop` (n_env 4, t 37, random dones, γ .99 λ .95, fp32 1e-6 vs naive reverse loop in Rust), `fused_mlp_matches_cpu_reference` (dims [8,64,64,2], tanh, fwd+bwd vs Rust f64 reference within fp32 tolerance; `#[ignore="gpu"]` for device run, CPU path always), `deterministic_reduce_bitwise_repeatable`.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement**; every kernel also has a Rust CPU reference function `*_cpu` used by tests and by `tfa verify` CPU fallback.
- [ ] **Step 4: Run** `cargo test -p fta-core` → PASS.
- [ ] **Step 5: Commit** `feat(native): philox/injected rng, deterministic reduce, GAE scan, fused MLP, cublasLt`

### Task 3: Optimizers, losses, rollout skeleton, async IO

**Files:**
- Create: `native/fta-core/src/optim.rs`, `src/loss.rs`, `src/rollout.rs`, `src/io.rs`, `kernels/optim.cu`, `kernels/loss.cu`
- Test: `native/fta-core/tests/train.rs`

**Interfaces:**
- Consumes: Tasks 1–2.
- Produces:
  - `FusedAdamW { lr: Buf<f32> /*device scalar*/, b1, b2, eps, wd }::step(stream, params: &[ParamView], grads, m, v, step: &Buf<i32>, clip_norm: Option<f32>)` — one multi-tensor kernel incl. global-norm clip, lr on device (graph-safe).
  - `Muon::step(...)` same shape, Newton–Schulz 5 iters bf16 for 2-D params, AdamW for others.
  - `ppo_loss(stream, logp_new, logp_old, adv, ret, value, entropy, clip: f32, vf_coef: f32, ent_coef: f32, out_loss, out_stats)`; normalizes adv in-kernel (flag `adv_norm`).
  - `Rollout<E: EnvKernels, P: PolicyKernels>` with `fn step_all(&mut self, stream)`, `fn collect(&mut self, stream, t_len)` writing into `RolloutBuf { obs, act, logp, rew, done, val }` SoA `[t_len, n_env, …]`; auto-reset via `done` mask; traits:
    - `trait EnvKernels { fn reset(&self, s: &Stream, mask: &Buf<u8>); fn step(&self, s: &Stream, act: &Buf<f32>, rew: &Buf<f32>, done: &Buf<u8>); fn observe(&self, s: &Stream, obs: &Buf<f32>); }`
    - `trait PolicyKernels { fn act(&self, s: &Stream, obs: &Buf<f32>, act: &Buf<f32>, logp: &Buf<f32>, val: &Buf<f32>); }`
  - `AsyncLog::push(stream, name, &Buf<f32>)` (pinned staging + background thread writer, CSV/JSONL), `AsyncCkpt::save(stream, tensors, path)` (safetensors).
- [ ] **Step 1: Failing tests** — `adamw_matches_cpu_formula` (3 tensors incl. odd length 1001, 5 steps, clip 1.0), `ppo_loss_matches_cpu`, `rollout_autoreset_timing` (toy env "counter" with done at t%7==6 on CPU path: reset indices exactly at those steps, buffers aligned), `async_log_no_sync_in_step` (guard scope around push).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(native): fused AdamW/Muon, PPO loss, rollout skeleton, async log/ckpt`

### Task 4: `tfa dissect` — computation spec

**Files:**
- Create: `harness/src/dissect.rs`, `harness/shim/tfa_dissect.py`, `skills/training-fast-anything/dissect.md` (spec format doc)
- Modify: `harness/src/main.rs` (subcommand), `harness/src/mcp.rs` (tool `tfa_dissect`)
- Test: `harness/tests/dissect.rs`, fixture `harness/tests/fixtures/cartpole_ppo/` (≈150-line numpy CartPole + numpy PPO, written in this task)

**Interfaces:**
- Produces: `tfa dissect --entry <cmd> [--steps N] --out .tfa/dissect/spec.yaml`. The shim runs the reference for N steps with `sys.settrace`/numpy hooks and emits: `state` (name, shape, dtype, owner), `rng_sites` (file:line, distribution, shape, count per step), `step_fns` (call order per iteration with file:line), `hyperparams` (constants read in the loop), `algo_guess` (ppo|sac|dqn|sft|unknown with evidence). `spec.yaml` schema struct `DissectSpec` in `dissect.rs` (serde), validated on write.
- [ ] **Step 1: Failing test** `dissect_cartpole_fixture`: run on fixture with N=20 → spec has state `x,x_dot,theta,theta_dot` shape `[n_env]` f64→ flagged `fp32_ok: true`, `rng_sites` ≥ 2 (reset uniform, action sampling), `algo_guess: ppo`, hyperparams contain `gamma: 0.99`.
- [ ] **Step 2: Run** `cargo test --release --test dissect` → FAIL.
- [ ] **Step 3: Implement.** `fp32_ok` = max relative error over N steps when the shim re-runs the step function with state cast to float32 ≤ 1e-4.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(tfa): dissect reference into computation spec`

### Task 5: `tfa baseline` (speed + truth in one run) and `tfa sol`

**Files:**
- Create: `harness/src/baseline.rs`, `harness/src/sol.rs`
- Modify: `main.rs`, `mcp.rs`, `harness/shim/tfa_shim.py` (truth + rng-draw recording hooks)
- Test: `harness/tests/baseline_sol.rs`

**Interfaces:**
- Consumes: Task 4 `DissectSpec`.
- Produces:
  - `tfa baseline --entry <cmd> --seeds 3 --steps N` → `.tfa/baseline/{speed.json, truth/seed<k>.safetensors, rng/seed<k>.safetensors}` in **one** execution per seed: steps/s (warm-up excluded), per-step state snapshots for first K=64 steps, losses per update, episode returns, every RNG draw keyed by `rng_sites` id. Also records `gpu_busy_by: [process names]`.
  - `tfa sol --spec spec.yaml --gpu auto` → `.tfa/sol.json`: per-step FLOPs and bytes (sim from state size × ops per spec, MLP from dims), device peaks (table in `sol.rs` incl. RTX 5070 Ti: fp32 ≈ 44 TFLOPS, bf16 tensor ≈ 176 TFLOPS dense, 896 GB/s), lower bound time per env-step, `max_speedup_vs_baseline`.
- [ ] **Step 1: Failing tests** `baseline_single_run_records_truth_and_speed` (fixture: one process spawn per seed — assert via counter file written by fixture), `rng_draws_replay_identically` (rerun fixture in replay mode consuming recorded draws → identical states), `sol_cartpole_bytes_bound` (n_env 4096 → bytes/step = 4096×(4 state+1 act+1 rew+…)×4 B, numbers asserted exactly from formula).
- [ ] **Step 2–4:** run → FAIL, implement, run → PASS.
- [ ] **Step 5: Commit** `feat(tfa): one-shot baseline (speed+truth+rng) and speed-of-light bound`

### Task 6: Contract format + `tfa native new`

**Files:**
- Create: `harness/src/contract.rs`, `harness/src/native_new.rs`, `skills/training-fast-anything/contract.md`, template dir `native/templates/rl_sim/` (workspace with crates `sim`, `obs`, `policy`, `algo`, `runner`, `datapath`, `verify` — each a stub implementing the Task 3 traits with `unimplemented!()` and a README of its module boundary)
- Modify: `main.rs`, `mcp.rs`
- Test: `harness/tests/contract.rs`

**Interfaces:**
- Consumes: Tasks 1–5.
- Produces:
  - `Contract` (serde YAML, `native/contract.yaml` in user project): `buffers: [{name, shape: [sym|int], dtype, layout: soa|aos|rowmajor, owner_module, readers: [module], lifetime: persistent|step|rollout}]`, `kernels: [{name, module, stream, reads: [buf], writes: [buf], launch: {grid_expr, block}}]`, `order: [kernel names per iteration]`, `events: [{after, before}]`, `flags: [{name, module, technique_ids: [..]}]`, `l1_cases: [{module, inputs: [buf@truth-slice], expect: [buf@truth-slice]}]`, `dims: {n_env, t_len, …}`.
  - `tfa contract check native/contract.yaml` — every buffer has one owner; every kernel read is written earlier in `order` or persistent; every stream crossing has an event; every flag's technique ids exist in `ontology/index.json`.
  - `tfa native new --spec spec.yaml --contract contract.yaml --out native/` — copies `fta-core` (vendored, not a dependency), instantiates template, generates `src/contract_gen.rs` (buffer structs with exact shapes/dtypes from the contract, so a module using a wrong type fails to compile).
- [ ] **Step 1: Failing tests** `contract_rejects_two_owners`, `contract_rejects_missing_event` (writer on stream `sim`, reader on `learn`, no event → error naming both kernels and the buffer), `contract_rejects_unknown_technique`, `native_new_compiles_skeleton` (`cargo check` on generated workspace for the cartpole contract fixture → success).
- [ ] **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5: Commit** `feat(tfa): contract format, checker, native project generator`

### Task 7: `tfa verify` L1–L3 and `tfa bisect`

**Files:**
- Create: `harness/src/verify.rs`, `harness/src/bisect.rs`
- Modify: `main.rs`, `mcp.rs`
- Test: `harness/tests/verify.rs`

**Interfaces:**
- Consumes: Task 5 truth/rng files, Task 6 contract `l1_cases`, `harness/src/numerics.rs` tolerance functions.
- Produces:
  - `tfa verify --native <bin> --layers L1,L2,L3 [--cpu]` → runs the native binary in `--fta-verify` mode (binary contract: reads `FTA_TRUTH_DIR`, `FTA_RNG_DIR`, writes `verify_out/*.safetensors`), compares:
    - L1 per `l1_cases`, dtype tolerances.
    - L2 trajectory: exact (tolerance) until horizon H, where H = first step at which reference-vs-reference with 1-ulp state perturbation exceeds tolerance (computed once at baseline, stored in `truth/horizon.json`); after H, distribution check.
    - L3 invariants: two-sample KS on per-step reward, episode length, and spec-declared invariants (energy etc.), p ≥ 0.01 passes.
  - Output `.tfa/verify.json` {layer, pass, first_failure: {buffer, step, index, got, want, rng_site?}}.
  - `tfa bisect --native-cmd <cmd> --flags all` → binary search over `FTA_OFF` subsets using `verify` as oracle; output the minimal failing flag set and the fastest passing flag set (by the single final bench already stored, no extra benches).
- [ ] **Step 1: Failing tests** `l1_reports_first_mismatch_with_buffer_name`, `l2_horizon_switches_to_distribution` (synthetic chaotic map x←4x(1−x): exact until H then KS), `l3_detects_reward_shift` (shift +5% → fail), `bisect_finds_single_bad_flag` (fake native: flag `bad3` corrupts output → result `["bad3"]` in ≤ ceil(log2(8))+1 verify calls).
- [ ] **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5: Commit** `feat(tfa): layered verify (L1-L3) and flag bisect`

### Task 8: `tfa train-eq` (L4, background)

**Files:**
- Create: `harness/src/train_eq.rs`
- Modify: `main.rs`, `mcp.rs`
- Test: `harness/tests/train_eq.rs`

**Interfaces:**
- Produces: `tfa train-eq --native-cmd <cmd> --reference-cmd <cmd>|--reference-logs <dir> --seeds 3 --metric <name> --samples N --delta 0.05 --background` → `.tfa/train_eq.json` {equal_samples: {native_iqm, ref_iqm, ci95, noninferior: bool}, equal_wallclock: {…}, status: running|pass|fail}. Accepts reference logs as CSV/JSONL/TensorBoard scalars. Reference runs start only after `.tfa/final_bench.json` exists (no overlap with the final measurement). On fail, spawns `tfa bisect` restricted to flags whose technique category is numerics/algorithm.
- [ ] **Step 1: Failing tests** `noninferior_pass_when_within_delta` (synthetic curves), `noninferior_fail_when_worse`, `reference_logs_csv_parsed`, `waits_for_final_bench`.
- [ ] **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5: Commit** `feat(tfa): training-outcome equivalence (L4)`

### Task 9: Skill rewrite — zero-question native rebuild flow with parallel module agents

**Files:**
- Modify: `skills/training-fast-anything/SKILL.md` (replace flow), `workflow.md`, `domains/rl-env.md`, `domains/sim.md`
- Create: `skills/training-fast-anything/native.md` (design rules from spec §4 verbatim as defaults + forbidden patterns), `verify.md`, `agents/module-agent.md` (prompt template for each of the 7 module agents: inputs = contract.yaml + spec.yaml + module README + ontology query results for its pillar; must apply every applicable technique, cite ids in `module/TECHNIQUES_APPLIED.md`, pass its L1 cases on CPU path before returning)
- Modify: `commands/tfa.md`, `harness/src/mcp.rs` prompt `speed_up_training` → new flow
- Test: `harness/tests/plugin_manifests.rs` (extend: SKILL.md mentions every new tool name; no tool referenced that does not exist)

**Interfaces:**
- Consumes: all tool names from Tasks 4–8.
- Flow encoded in SKILL.md (exact order, no user questions): `tfa_doctor` → `tfa_dissect` → `tfa_baseline` → `tfa_sol` → write `contract.yaml` (+ `tfa contract check`) → `tfa native new` → dispatch 7 module agents in parallel (sim, obs, policy, algo, runner, datapath, verify) with `agents/module-agent.md` → `cargo build --release` → one final run: `tfa verify --layers L1,L2,L3` + final bench → on fail `tfa bisect` → repair loop max 3 → `tfa train-eq --background` → `tfa report`.
- [ ] **Step 1: Failing test** `skill_references_only_existing_tools` and `skill_flow_has_no_user_question_steps` (no "ask the user" / AskUserQuestion in SKILL.md except doctor install hints).
- [ ] **Step 2–4:** FAIL → write docs → PASS.
- [ ] **Step 5: Commit** `feat(skill): zero-question native rebuild flow with contract-driven parallel agents`

### Task 10: End-to-end acceptance on CartPole PPO fixture

**Files:**
- Create: `examples/cartpole_ppo/` (reference = Task 4 fixture copy), `examples/cartpole_ppo/EXPECTED.md`
- Modify: `harness/src/report.rs` (or existing report code in `agent.rs`): add SOL %, technique ids applied, build/run instructions, L1–L4 status
- Test: `harness/tests/e2e_cartpole.rs`

**Interfaces:**
- Consumes: everything.
- [ ] **Step 1: Failing test** `e2e_cartpole_cpu`: run the skill's tool chain non-interactively via `tfa go --agent claude --flow native` on the fixture with `--cpu` → `native/` builds, L1 + L2 pass on CPU path, report exists with baseline and final numbers. `e2e_cartpole_gpu` (`#[ignore="gpu"]`): same on GPU, asserts final env-steps/s ≥ 10× baseline and L1–L3 pass.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** `--flow native` in `harness/src/agent.rs` (drives the SKILL.md order; module agents dispatched as parallel `claude -p` processes with `agents/module-agent.md`).
- [ ] **Step 4: Run** CPU test → PASS. GPU test when the kart job is not running: `FTA_GPU_TESTS=1 cargo test --release --test e2e_cartpole -- --ignored`.
- [ ] **Step 5: Commit** `test: end-to-end native rebuild on CartPole PPO`; push.
