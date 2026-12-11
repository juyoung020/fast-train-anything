# Native Rebuild (v1: RL + Sim) Implementation Plan — 병렬 한 번에 실행판

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax. 이 계획은 **웨이브(wave) 단위로 병렬 실행**한다. 같은 웨이브 안의 레인(lane)은 서로 다른 에이전트가 동시에 맡고, 각 작업의 **소유 파일** 밖은 건드리지 않는다(읽기는 자유).

**Goal:** 사용자가 "이 학습 빠르게 해줘"라고만 하면, 에이전트가 질문 없이 레퍼런스(파이썬 RL+시뮬 학습 코드)를 정답 기준으로만 쓰고 **Rust 호스트 + CUDA C++ 커널**로 물리 엔진까지 전부 새로 짠다. 측정은 처음 1회(속도 + 정답 출력 + 난수 기록을 **한 실행**에서), 끝 1회. 모든 기법을 한꺼번에 넣고, 계약서(contract)로 7개 모듈(sim, obs, policy, algo, runner, datapath, verify)을 병렬로 짓고, 실패했을 때만 고친다.

**Architecture:** 네 층.
1. `native/fta-core` — 미리 검증된 바닥 부품(아레나, CUDA Graph, Philox, 융합 MLP·옵티마이저 등). 생성 프로젝트에 소스째 복사(vendored).
2. `tools/fta-prof` — 처음·끝 측정을 맡는 우리 프로파일러. 처음 측정은 레퍼런스를 감싸 속도·병목을 재고, 끝 측정은 네이티브를 감싸 속도·%SOL·병목을 잰다. 예전 계획의 `tfa dissect`/`diagnose` 별도 실행은 없앤다 — 계산 명세 추출도 같은 1회 실행 안에서 shim 이 기록한다.
3. 하네스 `tfa` — `baseline`(fta-prof 1회 실행 오케스트레이션), `sol`, `contract check`, `native new`, `facts`, `card init/check/review/audit`, `verify`, `bisect`, `train-eq`, `report`, `go --flow native`. 전부 MCP 도구로도 노출.
4. 스킬 문서 — 질문 0회 흐름, 모듈 에이전트·카드 검토자 프롬프트.

**Tech Stack:** Rust 2021, cudarc 0.17 또는 직접 FFI, CUDA C++ (nvcc via `build.rs`, CUDA 13.4), cuBLASLt, CUB; 레퍼런스 쪽 기록은 Python 3 + numpy shim(`harness/shim/`); 텐서 교환은 safetensors.

**Specs:** `docs/superpowers/specs/2026-12-12-native-rebuild-design.md`, `docs/superpowers/specs/2026-12-12-fta-prof-design.md`, `docs/FTA_PROF_CAPABILITIES.md`, `ontology/cards/README.md`.

---

**Scope:** v1 = RL + 시뮬, 카트폴 PPO(`harness/tests/fixtures/cartpole_ppo`)로 검증. v2 = LLM(사전학습·파인튜닝, 이 계획 범위 밖, 카드 `ontology/cards/v2.md`).

## Global Constraints

- 스킬 산출물은 `<user project>/native/` (Cargo 워크스페이스). 레퍼런스 코드는 절대 수정하지 않는다.
- 생성 코드에 PyTorch/JAX/TF 와 외부 물리 엔진(MuJoCo, Isaac, Box2D, Brax) 없음 — 전부 새로 작성. 허용 벤더 라이브러리: cuBLAS/cuBLASLt/cuDNN/CUB/CUTLASS.
- 스킬 흐름에서 사용자 질문 0회. 측정은 처음 1회·끝 1회(실패로 수리했을 때만 끝 측정 재실행, 최대 3회).
- 기본 수치: bf16 계산 + fp32 누산·마스터 가중치, 시뮬 상태 fp32(명세가 fp64 필요라고 표시하면 fp64).
- 허용오차는 `harness/src/numerics.rs` 재사용: fp64 1e-12, fp32 1e-6 / 4 ULP, bf16/fp16 1e-2, 정수 정확.
- 생성 코드의 모든 최적화는 이름 붙은 플래그로 끌 수 있다(`FTA_OFF=<flag>[,<flag>]` 또는 cargo feature). 플래그마다 contract 에 기법 id 가 붙는다.
- 스텝 루프 안 호스트 동기화 0, 할당 0(`guard` 로 디버그 빌드에서 강제).
- 첫 대상: Windows 11, RTX 5070 Ti sm_120 16 GB. `sm_80;sm_89;sm_90;sm_120` 로 컴파일. Linux 는 CI 빌드.
- GPU 테스트는 `#[ignore = "gpu"]` 로 표시하고 `FTA_GPU_TESTS=1` 로 돌린다(GPU 없는 CI 에서 건너뛰기 위함, 이 머신에서는 작업마다 반드시 돌린다). 모든 작업은 CPU 로 확인 가능한 테스트를 함께 가진다(CUDA 커널마다 Rust CPU 참조 구현 `*_cpu`).
- 커밋: 저장소 기존 identity, 공동작성자 줄 없음. 작업 단위 커밋.
- 스킬·도구 텍스트는 영어, 사용자에게 출력하는 보고는 한국어.

## 측정 규칙 (fta-prof, 처음·끝 공통) — 모든 작업이 이 값을 쓴다

| 항목 | 값 | 비고 |
|---|---|---|
| 측정 예산 `--budget` | 60 s | 측정 구간(phase=measure)만 센다 |
| 기록 구간 예산 `--hold-budget` | 120 s | phase=record(정답·난수·명세 기록) 상한. 넘으면 shim 이 그때까지 기록한 K 로 `DONE` 을 쓴다 |
| steady 정지 | warmup 5 step, window 20 step, CV ≤ 2 % | `tools/fta-prof/src/steady.rs` 기본값 그대로 |
| 최소 step | 25 (warmup+window) | 예산 안에 못 채우면 `stop: budget`, `confidence: low` 로 기록하고 **재측정하지 않고** 진행 |
| deep 패스 (끝 측정만) | `--mode deep --top-k 3 --deep-budget 20` | 가장 오래 걸린 커널 3개만 카운터 재실행 |
| 다른 GPU 프로세스 | NVML 로 기록, `confidence: shared-gpu` 표시 | 측정은 계속 |
| step 경계 | GPU: NVTX `fta_step` / CPU 레퍼런스: `FTA_STEP_FILE` (shim 이 기록) | |

처음 측정 1회 = `fta-prof run --steps-file … --hold-until truth/DONE --hold-budget 120 --budget 60 --json -- python harness/shim/tfa_record.py -- <entry>`.
끝 측정 1회 = `fta-prof run --contract native/contract.yaml --mode deep --top-k 3 --deep-budget 20 --hold-until verify_out/DONE --budget 60 --json -- native/run --fta-final`. 네이티브 바이너리는 `--fta-final` 에서 (1) verify 구간: 주입 난수·결정성 모드로 K step 돌며 `verify_out/` 기록 → `DONE`, (2) measure 구간: 정상 플래그로 학습 루프, NVTX `fta_step`.

## 카드 장치 (기법 건너뛰기 방지) — 요약

1. **카드 전수 기록:** 모듈 에이전트는 `ontology/cards/<module>.md` 의 모든 id 에 대해 `native/cards/<module>.record.yaml` 에 한 줄씩 남긴다.
   - `applied`: `where: ["<path>:<line>", …]` 필수, 그 위치 ±3줄 안에 주석 `fta: <id>` 필수, 플래그로 끌 수 있는 기법이면 `flag:` (contract `flags` 에 같은 id 로 있어야 함).
   - `na`: `cond: <condition id>` 필수(`ontology/cards/conditions.yaml` 어휘), `reason:` 한 줄. 조건이 기계 판정형이면 `facts.json` 으로 참/거짓을 검사한다.
   - `todo` 는 제출 시 0개여야 한다.
2. **기계 검사기 `tfa card check`:** 기록이 카드의 모든 id 를 덮는지, 중복·모르는 id 없는지, `where` 파일·줄 존재와 `fta: <id>` 태그, `cond` 가 어휘에 있고 기계 판정형이면 facts 로 참인지, `flag` 가 contract 에 있는지, 카드 해시(`card_sha`)가 현재 카드와 같은지 확인. 코드에 `fta:` 태그가 있는데 기록이 없는 id 는 실패.
3. **독립 검토자:** 모듈마다 기록을 120개씩 조각(chunk)으로 나눠 빌더가 아닌 검토자 에이전트가 본다. 검토자는 카드 원문 + 기록 조각 + 코드 + facts 만 받는다(빌더의 설명은 받지 않음). 판정 `ok | wrong-na | fake-applied | weak-applied`. `ok` 가 아닌 항목은 빌더가 고치고 그 조각만 재검토.
4. **끝 측정 대조 `tfa card audit`:** fta-prof findings 의 기법 id(`techniques.rs` 매핑)를 기록과 대조. 기록에서 `na` 이거나 없는 id 가 finding 에 나오면 → 수리 항목(어느 모듈, 어느 커널, 어떤 finding). 판정형 `na` 라도 측정이 반박하면 수리.
5. **커널별 %SOL 검사:** contract 커널마다 `sol_min_pct` (설계 단계에서 bound 종류별 기본값: memory-bound 60 %, compute-bound 40 %, latency-bound 커널은 커널 수·launch 간격으로만 판정). fta-prof 의 contract roofline 으로 잰 값이 목표 미만이면 → 해당 모듈 수리 항목.

## 웨이브와 레인 한눈에

| 웨이브 | 레인(병렬) | 작업 | 선행 |
|---|---|---|---|
| W0 | — (에이전트 1명) | T0 뼈대·고정 인터페이스·픽스처 | 없음 |
| W1 | A native 바닥 | A1 → (A2 ∥ A3) | T0 |
| W1 | B fta-prof 확장 | B1 → B2 | T0 |
| W1 | C 레퍼런스 기록 | C1 → C2 (C2 는 B1 도 필요) | T0, B1 |
| W1 | D 계약·생성기 | D1 → D2 (D2 는 A3 도 필요) | T0, A3 |
| W1 | E 카드 장치 | E1 → (E2 ∥ E3) | T0 (E3 는 B2 출력 형식만, 구현 완료는 불필요) |
| W1 | F 검증 | F1 → F2, F3 은 F1 과 병렬 | T0 |
| W1 | G 보고·스킬 문서 | G1 ∥ G2 | T0 |
| W2 | — | H1 `tfa go --flow native` 오케스트레이션 | W1 전부 |
| W3 | — | H2 카트폴 끝-끝 수용 시험 | H1 |

W1 안에서 동시에 최대 10명(A2·A3·B·C·D·E2·E3·F1·F3·G1·G2 중 선행이 풀린 것)이 돈다. 레인 안 화살표는 같은 에이전트가 순서대로 해도 되고, `∥` 는 다른 에이전트가 동시에 해도 된다.

## 파일 소유표 (충돌 방지)

| 소유 작업 | 파일 |
|---|---|
| T0 (이후 동결, 바꾸려면 T0 소유자에게 요청) | `harness/src/main.rs`, `harness/src/mcp.rs`, `harness/src/contract_types.rs`, `harness/src/card_types.rs`, `harness/src/facts_types.rs`, `native/Cargo.toml`, `native/fta-core/Cargo.toml`, `native/fta-core/src/lib.rs`, `native/fta-core/build.rs`, `harness/tests/fixtures/cartpole_ppo/**`, `skills/training-fast-anything/contract.md`, `skills/training-fast-anything/interfaces.md` |
| A1 | `native/fta-core/src/{arena,stream,graph,guard,types}.rs`, `native/fta-core/kernels/common.cuh`, `native/fta-core/tests/foundation.rs` |
| A2 | `native/fta-core/src/{rng,reduce,mlp,gemm}.rs`, `kernels/{philox.cuh,reduce.cu,fused_mlp.cu}`, `tests/math.rs` |
| A3 | `native/fta-core/src/{optim,loss,rollout,io}.rs`, `kernels/{optim.cu,loss.cu}`, `tests/train.rs` |
| A1·A2·A3 각자 | `native/fta-core/TECHNIQUES.<part>.yaml` (`foundation`/`math`/`train`) |
| B1, B2 (같은 에이전트, 순서대로) | `tools/fta-prof/**` (단, `tools/fta-prof-model`, 수집기 crate 는 손대지 않음) |
| C1 | `harness/shim/tfa_record.py`, `harness/shim/tfa_replay.py`, `harness/shim/tests/**` |
| C2 | `harness/src/{baseline,sol}.rs`, `harness/tests/baseline_sol.rs` |
| D1 | `harness/src/contract_check.rs`, `harness/tests/contract.rs` |
| D2 | `harness/src/native_new.rs`, `native/templates/rl_sim/**`, `harness/tests/native_new.rs` |
| E1 | `ontology/cards/conditions.yaml`, `ontology/cards/requires.yaml`, `ontology/cards/build_requires.py`, `harness/src/cards.rs` (coverage 확장분만) |
| E2 | `harness/src/{facts,card_record}.rs`, `harness/tests/card_check.rs` |
| E3 | `harness/src/card_audit.rs`, `harness/tests/card_audit.rs` |
| F1, F2 | `harness/src/{verify,bisect}.rs`, `harness/tests/{verify,bisect}.rs` |
| F3 | `harness/src/train_eq.rs`, `harness/tests/train_eq.rs` |
| G1 | `harness/src/native_report.rs`, `harness/tests/native_report.rs` |
| G2 | `skills/training-fast-anything/{SKILL.md,workflow.md,native.md,verify.md,cards.md}`, `skills/training-fast-anything/agents/**`, `skills/training-fast-anything/domains/{rl-env,sim}.md`, `commands/tfa.md`, `harness/tests/plugin_manifests.rs` |
| H1 | `harness/src/agent_native.rs`, `harness/tests/flow_native.rs` |
| H2 | `examples/cartpole_ppo/**`, `harness/tests/fixtures/cartpole_native/**`, `harness/tests/e2e_cartpole.rs` |

`ontology/cards/build_cards.py`, `card_map.yaml`, `<module>.md` 는 이 계획의 어떤 작업도 고치지 않는다(카드 분류는 별도 작업이 진행 중). E1 은 별도 파일 `requires.yaml` 만 만든다.

---

## W0

### Task T0: 뼈대, 고정 인터페이스, 픽스처 (에이전트 1명, 다른 모든 작업의 선행)

**Files:** 위 소유표의 T0 행 전부 생성/수정.

**내용:**
- `harness/src/main.rs` / `mcp.rs`: 새 서브커맨드·MCP 도구를 한 번에 등록하고, 각각 아직 없는 모듈 함수로 보낸다. 새 모듈 파일(`baseline.rs`, `sol.rs`, `contract_check.rs`, `native_new.rs`, `facts.rs`, `card_record.rs`, `card_audit.rs`, `verify.rs`, `bisect.rs`, `train_eq.rs`, `native_report.rs`, `agent_native.rs`)은 `pub fn run(args: &<Args>) -> Res<Outcome> { Err(unimplemented_err("<name>")) }` 스텁으로 만든다(종료 코드 2). 이후 각 작업은 자기 모듈 파일만 채운다.
  - CLI: `tfa baseline`, `tfa sol`, `tfa contract check`, `tfa native new`, `tfa facts`, `tfa card init|check|review-split|review-merge|audit` (기존 `tfa card <module>|coverage` 유지), `tfa verify`, `tfa bisect`, `tfa train-eq`, `tfa report --native`, `tfa go --flow native`.
  - MCP: `tfa_baseline`, `tfa_sol`, `tfa_contract_check`, `tfa_native_new`, `tfa_facts`, `tfa_card_init`, `tfa_card_check`, `tfa_card_audit`, `tfa_verify`, `tfa_bisect`, `tfa_train_eq`, `tfa_report`.
  - 프롬프트 `speed_up_training` 본문은 `include_str!("../../skills/training-fast-anything/SKILL.md")` 그대로 두어 G2 가 SKILL.md 만 고치면 되게 한다.
- `harness/src/contract_types.rs` — contract 스키마(serde, 로드·저장만, 검사 로직 없음):
  `Contract { dims: BTreeMap<String,i64>, buffers: Vec<Buffer>, kernels: Vec<Kernel>, order: Vec<String>, events: Vec<Event>, flags: Vec<Flag>, l1_cases: Vec<L1Case>, modules: BTreeMap<String, ModuleDecl> }`
  `Buffer { name, shape: Vec<Dim /*sym|int*/>, dtype, layout: soa|aos|rowmajor, owner_module, readers: Vec<String>, lifetime: persistent|step|rollout }`
  `Kernel { name, module, stream, reads, writes, launch: {grid_expr, block}, flops: Option<Expr>, bytes: Option<Expr>, bound: memory|compute|latency, sol_min_pct: Option<f64> }` — `name/reads/writes/flops/bytes` 는 `tools/fta-prof/src/contract.rs` 가 이미 읽는 필드와 같은 이름·의미.
  `Flag { name, module, technique_ids: Vec<String> }`, `Event { after, before }`, `L1Case { module, inputs: Vec<String /*buf@truth-slice*/>, expect: Vec<String> }`, `ModuleDecl { dir, owns_files: Vec<glob> }`.
- `harness/src/card_types.rs` — 기록·검토 스키마:
  `Record { module, card_sha: String, entries: Vec<Entry> }`, `Entry { id, status: applied|na|todo, where_: Vec<String> /*"path:line"*/, flag: Option<String>, cond: Option<String>, reason: Option<String> }`
  `Review { module, chunk: u32, reviewer: String, verdicts: Vec<{id, verdict: ok|wrong-na|fake-applied|weak-applied, note}> }`
  `AuditItem { kind: finding-vs-na|finding-vs-missing|below-sol|card-check, module, technique_id: Option<String>, kernel: Option<String>, finding: Option<String>, evidence: String }`
- `harness/src/facts_types.rs` — `Facts` 키 고정: `gpu_name, sm: (u32,u32), sm_count, vram_gb, numa_nodes, cpu_cores, os, has_nvcc, has_gpu, gpu_shared, n_env, obs_dim, act_dim, act_kind (discrete|continuous), net_hidden_max, has_conv, has_rnn, has_contacts, sim_dof, algo (ppo|sac|dqn|unknown), state_dtype, multi_gpu, uses_dataloader, has_images`.
- `skills/training-fast-anything/interfaces.md` — 위 세 스키마, fta-prof 새 플래그 이름(B1), `summary.json` 새 필드(B1·B2), 네이티브 바이너리 실행 약속(`--fta-final`, `--fta-verify`, `FTA_TRUTH_DIR`, `FTA_RNG_DIR`, `FTA_OFF`, `verify_out/*.safetensors`, `verify_out/DONE`, NVTX `fta_step`), `.tfa/` 디렉터리 배치를 글로 고정. **W1 작업은 이 문서를 계약으로 삼는다.**
- `skills/training-fast-anything/contract.md` — contract 작성법(설계 단계 에이전트용), `sol_min_pct` 기본값 표.
- `native/` 워크스페이스와 `fta-core` crate 뼈대: `lib.rs` 에 `pub mod arena; stream; graph; guard; types; rng; reduce; mlp; gemm; optim; loss; rollout; io;` 를 모두 선언하고 각 파일은 빈 모듈. `build.rs` 는 `kernels/*.cu` 가 없으면 건너뛴다(CPU 빌드 가능).
- 픽스처 `harness/tests/fixtures/cartpole_ppo/`: `reference.py`(≈150줄 numpy CartPole + numpy PPO, `--seed`, `--n-env`, `--iters`), `contract.yaml`(카트폴용 완성 contract: 커널 `sim_step`, `observe_reward_reset`, `policy_fwd`, `policy_bwd`, `gae`, `ppo_loss`, `adamw`, 플래그·`sol_min_pct` 포함), `facts.json`(단일 GPU 단일 소켓 예시).

- [ ] **Step 1: Failing test** `harness/tests/cli.rs` 에 `new_subcommands_registered_and_unimplemented`(모든 새 서브커맨드가 종료 코드 2 + "unimplemented"), `contract_fixture_roundtrip`(fixture contract 로드→저장→동일), `fta_prof_reads_fixture_contract`(`tools/fta-prof` 의 `Contract::load` 가 같은 파일을 읽고 `expected()` 가 모든 커널에 대해 Ok).
- [ ] **Step 2: Run** `cargo test --manifest-path harness/Cargo.toml` → FAIL.
- [ ] **Step 3: Implement** 위 내용.
- [ ] **Step 4: Run** `cargo test` (harness), `cargo check --manifest-path native/Cargo.toml`, `cargo test --manifest-path tools/Cargo.toml -p fta-prof` → PASS, 기존 테스트 전부 PASS.
- [ ] **Step 5: Commit** `chore(native): scaffold, frozen interfaces, cartpole fixture`

**Acceptance:** 세 워크스페이스가 빌드되고, `interfaces.md` 만 읽고 W1 작업을 시작할 수 있다.

---

## W1 (병렬)

### Lane A — `native/fta-core` 바닥 부품

모든 A 작업 공통: 커널마다 Rust CPU 참조 `*_cpu`, 기법 구현 위치에 `// fta: <id>` 주석, 자기 파트의 `TECHNIQUES.<part>.yaml`(`- {id, where: [path:line], flag?}`)을 남긴다. 모듈 에이전트는 vendored fta-core 위치를 `applied` 근거로 인용할 수 있다.

#### Task A1: arena, stream/event, CUDA Graph, guard

**Interfaces (Produces):**
- `Ctx::new(device: usize) -> Result<Ctx>` (GPU 없으면 CPU 모드), `Ctx::stream(&self, name: &str) -> Stream`, `Stream::record(&self) -> Event`, `Stream::wait(&self, e: &Event)`
- `Arena::new(ctx, bytes) -> Result<Arena>`; `Arena::alloc<T: DType>(&mut self, name, len, align) -> Result<Buf<T>>`; `Arena::freeze()`; `Arena::layout() -> Vec<(String, usize, usize)>`
- `Graph::capture(stream, f) -> Result<Graph>`; `Graph::launch(&self, stream)`
- `guard::step_scope() -> StepGuard` — 디버그 빌드에서 범위 안 호스트 동기화·D2H·아레나 할당을 세고 `Drop` 에서 위치와 함께 panic.
- `fta_core_build::compile_cuda(files, archs)` — 생성 crate 의 `build.rs` 가 재사용.
- [ ] Step 1 Failing tests (`tests/foundation.rs`): `arena_offsets_aligned_and_named`(f32 7·13·256개, align 256 → offset 0·256·512), `arena_alloc_after_freeze_errors`, `guard_panics_on_sync_in_step`(`should_panic(expected="host sync")`), `graph_replays_kernel`(`#[ignore="gpu"]`, axpy 캡처 3회 → y = x·3a + y0).
- [ ] Step 2 `cargo test -p fta-core` → FAIL. Step 3 구현(아레나 = `cuMemAlloc` 1회 위 오프셋 장부, CPU 모드 `Vec<u8>`). Step 4 → PASS, 그리고 `FTA_GPU_TESTS=1 cargo test -p fta-core -- --ignored` → PASS.
- [ ] Step 5 Commit `feat(native): fta-core arena, streams, graph capture, step guard`

#### Task A2: RNG, reduce/scan, fused MLP, GEMM (A1 뒤, A3 와 병렬)

**Interfaces:** `Philox::new(seed)`, device `philox4x32(uint4, uint2) -> uint4`, `Philox::uniform_cpu(stream_id, n)` 장치와 비트 동일; `InjectedRng`(기록 난수 버퍼 + 커서, Philox 와 같은 호출면, 플래그 `rng_injected`); `reduce_sum(stream, x, out, deterministic)`; `scan_discounted(stream, rewards, dones, values, gamma, lam, adv_out, ret_out, n_env, t_len)`(역방향 선형 점화식 병렬 스캔); `FusedMlp::new(arena, dims, act, dtype)` + `forward`/`backward`(모든 hidden ≤ 256 이면 전 층 한 커널, 아니면 층별 `gemm_lt`); `gemm_lt(stream, a, b, c, m, n, k, ta, tb, alpha, beta, epilogue: None|Bias|BiasRelu|BiasTanh)`.
- [ ] Step 1 Failing tests (`tests/math.rs`): `philox_cpu_matches_known_vector`(Random123 KAT: key (0,0), ctr 0 → 0x6627e8d5 0xe169c58d 0xbc57ac4c 0x9b00dbd8), `gae_scan_matches_cpu_loop`(n_env 4, t 37, 무작위 done, γ .99 λ .95, fp32 1e-6), `fused_mlp_matches_cpu_reference`(dims [8,64,64,2] tanh, fwd+bwd vs f64 참조; 장치 실행은 `#[ignore="gpu"]`), `deterministic_reduce_bitwise_repeatable`.
- [ ] Step 2–4 FAIL → 구현 → PASS. Step 5 Commit `feat(native): philox/injected rng, deterministic reduce, GAE scan, fused MLP, cublasLt`

#### Task A3: 옵티마이저, 손실, 롤아웃 골격, 비동기 IO (A1 뒤, A2 와 병렬)

**Interfaces:** `FusedAdamW{lr: Buf<f32> /*장치 스칼라, graph 안전*/, b1, b2, eps, wd}::step(stream, params, grads, m, v, step, clip_norm)` (전역 노름 클립 포함 멀티텐서 1커널); `Muon::step(...)`(2-D 는 Newton–Schulz 5회 bf16, 나머지 AdamW); `ppo_loss(stream, logp_new, logp_old, adv, ret, value, entropy, clip, vf_coef, ent_coef, out_loss, out_stats)`(adv 정규화 커널 안, 플래그 `adv_norm`); `Rollout<E: EnvKernels, P: PolicyKernels>::{step_all, collect}` → `RolloutBuf{obs, act, logp, rew, done, val}` SoA `[t_len, n_env, …]`, done 마스크 자동 리셋;
`trait EnvKernels { fn reset(&self, s:&Stream, mask:&Buf<u8>); fn step(&self, s:&Stream, act:&Buf<f32>, rew:&Buf<f32>, done:&Buf<u8>); fn observe(&self, s:&Stream, obs:&Buf<f32>); }`
`trait PolicyKernels { fn act(&self, s:&Stream, obs:&Buf<f32>, act:&Buf<f32>, logp:&Buf<f32>, val:&Buf<f32>); }`
`AsyncLog::push(stream, name, &Buf<f32>)`(핀 메모리 스테이징 + 백그라운드 스레드, CSV/JSONL), `AsyncCkpt::save(stream, tensors, path)`(safetensors).
- [ ] Step 1 Failing tests (`tests/train.rs`): `adamw_matches_cpu_formula`(길이 1001 포함 3텐서, 5스텝, clip 1.0), `ppo_loss_matches_cpu`, `rollout_autoreset_timing`(장난감 env 에서 t%7==6 done → 정확히 그 스텝에 리셋, 버퍼 정렬), `async_log_no_sync_in_step`(guard 범위 안 push).
- [ ] Step 2–4 FAIL → 구현 → PASS. Step 5 Commit `feat(native): fused AdamW/Muon, PPO loss, rollout skeleton, async log/ckpt`

**Lane A acceptance:** `cargo test -p fta-core` PASS(CPU), `FTA_GPU_TESTS=1` GPU 테스트 PASS, `TECHNIQUES.*.yaml` 의 모든 위치에 `fta:` 태그 존재(E2 의 검사기로 재확인 가능).

### Lane B — `tools/fta-prof` 확장 (에이전트 1명, B1 → B2)

#### Task B1: 처음 측정용 기능 — CPU 레퍼런스 step 경계, 기록 구간 보류, 예산 규칙

**Files:** `tools/fta-prof/src/{main.rs,run.rs,steady.rs,output.rs}`, `tools/fta-prof/tests/hold_steps.rs`

**Interfaces (Produces, `interfaces.md` 에 고정된 이름):**
- `--steps-file <path>`: 대상이 한 줄에 `<phase> <t_ns>` (`phase` = `rec`|`measure`)를 덧붙이는 파일을 꼬리 읽기해 step 경계로 쓴다. `rec` step 은 steady·통계에서 제외. GPU 가 없는 레퍼런스(numpy)에서 steady 정지가 동작하게 한다.
- `--hold-until <path>` + `--hold-budget <s>`(기본 120): 그 파일이 생기기 전에는 steady·budget 으로 대상을 죽이지 않는다(hold-budget 이 지나면 경고 후 측정 시작). `--budget` 은 hold 해제(또는 첫 `measure` step) 시점부터 센다.
- `--env-per-step <n>`: summary 에 `env_steps_per_s` 를 계산.
- `summary.json` 새 필드: `steps.per_s`, `steps.env_per_s`, `measurement.stop` (`steady|budget|exited`), `measurement.confidence` (`ok|low|shared-gpu`), `measurement.hold_s`, `gpu_other_processes`.
- [ ] Step 1 Failing tests: `steps_file_drives_steady_stop`(가짜 대상이 rec 10줄 뒤 measure 줄을 일정 간격으로 씀 → stop=steady, rec 제외 step 수 ≥ 25), `hold_until_prevents_early_kill`(대상이 5 s 뒤 DONE 생성, budget 2 s → DONE 전에 죽이지 않음, budget 은 그 뒤부터), `budget_without_steady_marks_low_confidence`, `summary_under_8kb_with_new_fields`.
- [ ] Step 2–4 FAIL → 구현 → PASS (`cargo test -p fta-prof`). Step 5 Commit `feat(fta-prof): steps-file, hold-until, env-steps/s, confidence`

#### Task B2: 끝 측정용 기능 — 모듈 귀속, 커널별 %SOL 목표 판정

**Files:** `tools/fta-prof/src/{contract.rs,analyze.rs,techniques.rs,output.rs}`, `tools/fta-prof/tests/sol_target.rs`

**Interfaces:**
- contract 커널의 `module`, `bound`, `sol_min_pct` 를 읽는다(없으면 bound 기본값 memory 60 / compute 40).
- `summary.json` 새 필드 `sol_check: [{kernel, module, bound, pct, target, pass}]`(모든 contract 커널, 측정에 안 나온 커널은 `pass: false, pct: null, note: "not launched"`).
- 새 finding `below-sol-target`(severity = 해당 커널 시간 비율), `where_` = 커널 이름, 새 필드 없이 evidence 에 `module=<m> pct=<x> target=<y>`. `techniques.rs` 에 매핑 추가(`roofline-analysis`, `kernel-fusion`, `vectorized-128bit-loads`, `tensor-core-mma-fragments` 등 card_map 에 있는 id 만 — 기존 테스트가 검사).
- 모든 finding 의 evidence 에 contract 로 찾은 `module=<m>` 를 붙인다(커널 이름 → contract kernel → module).
- [ ] Step 1 Failing tests: `sol_check_lists_every_contract_kernel`(fixture contract + 합성 session), `below_target_emits_finding_with_module`, `not_launched_kernel_fails`, 기존 `all_technique_ids_exist_in_card_map` 계속 PASS.
- [ ] Step 2–4 FAIL → 구현 → PASS. Step 5 Commit `feat(fta-prof): per-kernel SOL targets and module attribution`

### Lane C — 처음 측정 1회 (레퍼런스 기록)

#### Task C1: shim — 명세·정답·난수를 같은 실행에서 기록

**Files:** `harness/shim/tfa_record.py`, `harness/shim/tfa_replay.py`, `harness/shim/tests/test_record.py` (기존 `tfa_shim.py` 는 읽기만)

**Interfaces:** `python tfa_record.py --out .tfa/baseline --k 64 [--n-env-hint N] -- <entry argv>`
- 기록 구간(처음 K step): `sys.setprofile` + numpy/random/torch 난수 함수 래핑으로 `spec.yaml`(state 이름·모양·dtype, `rng_sites` file:line·분포·모양·스텝당 횟수, `step_fns` 호출 순서, 루프에서 읽은 하이퍼파라미터, `algo_guess` + 근거, `fp32_ok`), `truth/seed0.safetensors`(K step 상태 스냅샷, 업데이트별 손실, 에피소드 리턴), `rng/seed0.safetensors`(site id 별 실제 뽑힌 값)를 쓴 뒤 `truth/DONE` 생성, 훅 해제.
- 측정 구간: 훅 없이 그대로 실행, step 마다 `FTA_STEP_FILE` 에 `measure <t_ns>`(기록 구간에는 `rec`).
- step 경계 = 명세가 찾은 바깥 루프 함수 1회 호출(못 찾으면 가장 많이 반복된 최상위 호출).
- `tfa_replay.py --rng .tfa/baseline/rng --perturb-ulp 1` : 기록 난수를 주입해 레퍼런스를 다시 돌린다(측정 아님) — 주입 정확성 확인과 발산 지평 H 계산용.
- [ ] Step 1 Failing tests(pytest, fixture `cartpole_ppo/reference.py`): `spec_has_cartpole_state`(state `x,x_dot,theta,theta_dot` 모양 `[n_env]`, `fp32_ok: true`, `rng_sites ≥ 2`, `algo_guess: ppo`, `gamma: 0.99`), `truth_done_written_before_measure_steps`, `replay_with_recorded_rng_is_identical`, `steps_file_has_rec_then_measure`.
- [ ] Step 2–4 FAIL → 구현 → PASS. Step 5 Commit `feat(shim): one-run spec+truth+rng recording and replay`

#### Task C2: `tfa baseline` (fta-prof 1회 실행) 와 `tfa sol` (C1·B1 뒤)

**Files:** `harness/src/baseline.rs`, `harness/src/sol.rs`, `harness/tests/baseline_sol.rs`

**Interfaces:**
- `tfa baseline --entry "<cmd>" [--k 64] [--fta-prof <bin>]` → 정확히 **한 번** `fta-prof run --steps-file … --hold-until .tfa/baseline/truth/DONE --hold-budget 120 --budget 60 --env-per-step <n_env> --json --out .tfa/baseline/prof -- python tfa_record.py …` 실행. 산출: `.tfa/baseline/{prof/, spec.yaml, truth/, rng/, speed.json}`. `speed.json` = fta-prof summary 의 `steps.per_s`, `env_per_s`, `stop`, `confidence`, 레퍼런스 병목 findings 상위 5개(설계 참고용).
- 측정 뒤(측정 아님) `tfa_replay.py` 로 발산 지평 H 계산 → `truth/horizon.json`.
- `tfa sol --spec spec.yaml --contract native/contract.yaml? --gpu auto` → `.tfa/sol.json`: 스텝당 FLOPs·바이트(시뮬은 상태 크기 × 명세 연산, MLP 는 dims), 장치 피크 표(RTX 5070 Ti: fp32 ≈ 44 TFLOPS, bf16 텐서 ≈ 176 TFLOPS dense, 896 GB/s), env-step 당 하한 시간, `max_speedup_vs_baseline`.
- [ ] Step 1 Failing tests: `baseline_spawns_reference_once`(fixture 가 카운터 파일에 실행 횟수를 씀 → 1), `baseline_outputs_complete`(spec·truth·rng·speed·horizon 모두 존재), `sol_cartpole_bytes_bound`(n_env 4096 → 공식대로 정확한 바이트 수).
- [ ] Step 2–4 FAIL → 구현 → PASS. Step 5 Commit `feat(tfa): one-shot baseline via fta-prof and speed-of-light bound`

### Lane D — 계약 검사와 프로젝트 생성

#### Task D1: `tfa contract check`

**Files:** `harness/src/contract_check.rs`, `harness/tests/contract.rs`

**Interfaces:** `tfa contract check native/contract.yaml` — 버퍼마다 소유 모듈 1개; 커널이 읽는 버퍼는 `order` 상 앞에서 쓰였거나 persistent; 스트림을 건너는 읽기에는 event; 플래그 기법 id 가 `ontology/index.json` 에 존재; 모든 커널에 `module` 과 `bound`; `sol_min_pct` 없으면 기본값을 채워 경고; 모듈의 `owns_files` 가 서로 겹치지 않음.
- [ ] Step 1 Failing tests: `rejects_two_owners`, `rejects_missing_event`(오류에 두 커널과 버퍼 이름), `rejects_unknown_technique`, `rejects_overlapping_module_files`, `accepts_cartpole_fixture`.
- [ ] Step 2–4 → Step 5 Commit `feat(tfa): contract checker`

#### Task D2: `tfa native new` + 템플릿 (D1·A3 뒤)

**Files:** `harness/src/native_new.rs`, `native/templates/rl_sim/**`, `harness/tests/native_new.rs`

**Interfaces:** `tfa native new --spec spec.yaml --contract contract.yaml --out native/` — fta-core 를 소스째 복사, 템플릿 워크스페이스(crate `sim obs policy algo runner datapath verify`, 각 crate 는 A3 트레이트를 `unimplemented!()` 로 구현한 스텁 + 모듈 경계 README) 생성, `src/contract_gen.rs`(contract 의 버퍼를 정확한 모양·dtype 구조체로 → 잘못된 타입을 쓰면 컴파일 실패), `native/run` 스크립트(`--fta-final`, `--fta-verify` 진입점 포함), `native/cards/`(빈 폴더). contract `modules.<m>.owns_files` 를 그대로 모듈 폴더에 맞춘다.
- [ ] Step 1 Failing tests: `native_new_compiles_skeleton`(fixture contract → 생성 워크스페이스 `cargo check` 성공), `wrong_dtype_fails_to_compile`(생성 코드에 f16 대입을 넣으면 실패), `vendored_core_identical`(복사본 해시 = 원본).
- [ ] Step 2–4 → Step 5 Commit `feat(tfa): native project generator from contract`

### Lane E — 카드 장치

#### Task E1: 적용 조건 어휘와 기법별 `requires`

**Files:** `ontology/cards/conditions.yaml`, `ontology/cards/build_requires.py`, `ontology/cards/requires.yaml`(생성물), `harness/src/cards.rs`(coverage 확장만), `harness/tests/cards_requires.rs`

**내용:**
- `conditions.yaml`: 조건 id → `{predicate: "<facts 식>" | null, judgement: bool, text}`. 최소 어휘: `cpu-host-only`(기법이 CPU 시뮬·CPU 추론 전용, predicate `has_gpu`), `multi-gpu-only`(`!multi_gpu`), `multi-socket-only`(`numa_nodes == 1`), `conv-only`(`!has_conv`), `rnn-only`(`!has_rnn`), `contact-only`(`!has_contacts`), `image-only`(`!has_images`), `dataloader-only`(`!uses_dataloader`), `discrete-only`/`continuous-only`(`act_kind`), `large-gemm-only`(`net_hidden_max <= 256`), `hw-feature:<f>`(sm 표로 판정), `framework-only`(PyTorch/JAX 안에서만 의미 — 생성 코드엔 프레임워크 없음, predicate `true`), `superseded-by:<id>`(judgement, 그 id 가 applied 여야 함), `other`(judgement, 검토자 필수 확인).
- `build_requires.py`: `card_map.yaml` + `TECHNIQUES.md` + `index.json` 을 읽고 키워드 규칙으로 id 마다 `requires: [cond…]` 를 붙여 `requires.yaml` 에 쓴다(카드 파일은 건드리지 않음). 확실하지 않으면 비워 둔다(비면 자동 na 안 됨).
- `tfa card coverage` 확장: `requires.yaml` 의 모든 id 가 card_map 에 있고 모든 조건이 어휘에 있는지.
- [ ] Step 1 Failing tests: `requires_ids_known`, `requires_conditions_in_vocabulary`, `predicates_parse_against_facts_schema`(모든 predicate 가 `facts_types.rs` 키만 사용).
- [ ] Step 2–4 → Step 5 Commit `feat(cards): applicability conditions and per-technique requires`

#### Task E2: `tfa facts`, `tfa card init`, `tfa card check`, 검토 조각 나누기·합치기 (E1 뒤, E3 와 병렬)

**Files:** `harness/src/facts.rs`, `harness/src/card_record.rs`, `harness/tests/card_check.rs`

**Interfaces:**
- `tfa facts --spec .tfa/baseline/spec.yaml --contract native/contract.yaml --out native/facts.json` — 기존 `doctor` 결과 + 명세 + contract 에서 `Facts` 를 채운다.
- `tfa card init <module> --facts native/facts.json --out native/cards/<module>.record.yaml` — 카드의 모든 id 로 기록을 만들고, `requires` 조건이 facts 로 참인 id 는 `status: na, cond, reason: "auto: <predicate>"` 로, 나머지는 `todo`. `card_sha` 기록.
- `tfa card check <module>|--all [--root native/]` — 「카드 장치」 2번 규칙 전부. 실패 출력은 `{id, problem, hint}` 목록(JSON). 추가로 `applied` 의 `where` 가 그 모듈 `owns_files` 또는 vendored `fta-core` 안인지 확인.
- `tfa card review-split <module> --chunk 120 --out native/cards/<module>.review/` → `chunk-<n>.input.yaml`(카드 원문 줄 + 기록 + 인용 코드 조각 ±10줄 + facts). `tfa card review-merge <module>` → 모든 조각에 `chunk-<n>.review.yaml` 이 있고 `ok` 아닌 판정이 없을 때만 PASS, 아니면 `{chunk, id, verdict, note}` 목록.
- [ ] Step 1 Failing tests: `init_covers_every_card_id`, `init_auto_na_only_when_predicate_true`, `check_fails_on_missing_id`, `check_fails_on_todo`, `check_fails_when_where_line_lacks_tag`, `check_fails_on_unknown_cond`, `check_fails_when_mechanical_cond_false`(facts 가 `numa_nodes: 2` 인데 `multi-socket-only` na), `check_fails_on_orphan_tag`, `check_fails_on_stale_card_sha`, `check_fails_when_flag_not_in_contract`, `review_merge_blocks_on_dispute`.
- [ ] Step 2–4 → Step 5 Commit `feat(tfa): facts, card records, mechanical card check, review chunks`

#### Task E3: `tfa card audit` — 끝 측정 findings → 기법 id → 수리 목록 (E1 뒤, E2 와 병렬)

**Files:** `harness/src/card_audit.rs`, `harness/tests/card_audit.rs`

**Interfaces:** `tfa card audit --prof .tfa/final/prof --records native/cards --contract native/contract.yaml --out .tfa/audit.json`
- fta-prof `summary.json`/`analysis.json` 을 읽어 finding 마다 기법 id(이미 finding 에 들어 있음)와 `module=`(B2 가 evidence 에 붙임; 없으면 기법 id 의 card_map 모듈 전부)를 얻는다.
- 그 모듈 기록에서 id 가 `na` → `finding-vs-na`, 없음 → `finding-vs-missing`, `applied` 인데 finding 이 severity ≥ 0.05 → `applied-but-flagged`(정보, 검토자 재확인 대상). `sol_check` 의 `pass:false` → `below-sol`. severity < 0.02 finding 은 무시(잡음).
- 출력 `AuditItem` 목록(모듈별로 묶음)과 `verdict: clean|repair`.
- [ ] Step 1 Failing tests(합성 summary + fixture 기록): `finding_on_na_technique_triggers_repair`, `finding_on_missing_id_triggers_repair`, `below_sol_kernel_triggers_repair_for_owner_module`, `tiny_findings_ignored`, `clean_when_all_applied_and_sol_met`.
- [ ] Step 2–4 → Step 5 Commit `feat(tfa): audit final profile against card records and SOL targets`

### Lane F — 검증

#### Task F1: `tfa verify` L1–L3 → F2 `tfa bisect` (같은 에이전트 순서대로)

**Files:** `harness/src/verify.rs`, `harness/src/bisect.rs`, `harness/tests/{verify,bisect}.rs`

**Interfaces:**
- `tfa verify --out-dir verify_out --truth .tfa/baseline/truth --contract native/contract.yaml --layers L1,L2,L3` — 끝 측정 실행이 이미 쓴 `verify_out/` 을 비교만 한다(별도 실행 없음). `--run <bin>` 을 주면 직접 `--fta-verify` 로 실행(수리 루프·bisect 용, 측정 아님).
  - L1: contract `l1_cases` 를 dtype 허용오차로.
  - L2: 지평 H(`horizon.json`)까지 정확 비교, 그 뒤 분포 비교.
  - L3: 스텝 보상·에피소드 길이·명세 불변량에 두 표본 KS, p ≥ 0.01 통과.
  - 출력 `.tfa/verify.json` `{layer, pass, first_failure: {buffer, step, index, got, want, rng_site?}}` — 불일치 원인이 주입 안 된 난수 지점이면 그 `rng_site` 를 지목.
- `tfa bisect --run <bin> --flags all` — `FTA_OFF` 부분집합 이분 탐색, 판정자는 `verify --run`. 최소 실패 플래그 집합과 "검증 통과 가장 빠른 판"(이미 있는 끝 측정 수치 + 꺼진 플래그 목록, 추가 벤치 없음).
- [ ] Step 1 Failing tests: `l1_reports_first_mismatch_with_buffer_name`, `l2_horizon_switches_to_distribution`(혼돈 사상 x←4x(1−x)), `l3_detects_reward_shift`(+5 % → 실패), `unreplayed_rng_site_named`, `bisect_finds_single_bad_flag`(가짜 바이너리, 플래그 `bad3` → `["bad3"]`, verify 호출 ≤ ceil(log2 8)+1).
- [ ] Step 2–4 → Step 5 Commit `feat(tfa): layered verify (L1-L3) and flag bisect`

#### Task F3: `tfa train-eq` (L4, 백그라운드, F1 과 병렬)

**Files:** `harness/src/train_eq.rs`, `harness/tests/train_eq.rs`

**Interfaces:** `tfa train-eq --native-cmd <cmd> --reference-cmd <cmd>|--reference-logs <dir> --seeds 3 --metric <name> --samples N --delta 0.05 --background` → `.tfa/train_eq.json` `{equal_samples: {native_iqm, ref_iqm, ci95, noninferior}, equal_wallclock: {…}, status: running|pass|fail}`. 레퍼런스 로그 CSV/JSONL/TensorBoard 스칼라. 레퍼런스 실행은 `.tfa/final/prof/summary.json` 이 생긴 뒤에만 낮은 우선순위로 시작. 실패 시 numerics/algorithm 범주 플래그로 제한한 `tfa bisect` 시작.
- [ ] Step 1 Failing tests: `noninferior_pass_when_within_delta`, `noninferior_fail_when_worse`, `reference_logs_csv_parsed`, `waits_for_final_profile`.
- [ ] Step 2–4 → Step 5 Commit `feat(tfa): training-outcome equivalence (L4)`

### Lane G — 보고와 스킬 문서 (서로 병렬)

#### Task G1: `tfa report --native`

**Files:** `harness/src/native_report.rs`, `harness/tests/native_report.rs`

**Interfaces:** `tfa report --native --root .` → `.tfa/REPORT.md`(한국어) + `.tfa/report.json`: 처음·끝 `env_steps_per_s` 와 배수(`fta-prof diff .tfa/baseline/prof .tfa/final/prof` 결과 포함), `sol.json` 대비 %, 커널별 `sol_check` 표, 모듈별 적용 기법 수·na 수(조건별), 검토 결과, audit 결과, L1–L3 결과와 L4 상태, 측정 신뢰도(`confidence`, 다른 GPU 프로세스), 꺼진 플래그, 빌드·실행법.
- [ ] Step 1 Failing tests: `report_contains_speedup_and_sol`, `report_lists_applied_counts_per_module`, `report_marks_unverified_when_l1_fails`, `report_shows_low_confidence_measurement`.
- [ ] Step 2–4 → Step 5 Commit `feat(tfa): native rebuild report`

#### Task G2: 스킬 문서 — 질문 0회 흐름, 모듈 에이전트·검토자 프롬프트

**Files:** 소유표 G2 행.

**내용:**
- `SKILL.md`: 아래 「런타임 흐름」을 정확한 순서로(사용자 질문 없음, doctor 설치 안내만 예외). 반목표(빨라졌지만 학습 결과 악화, 검증 없는 보고, 하드코딩·레퍼런스 출력 복사, 빌드 불가 산출물).
- `native.md`: 설계 기본 규칙(GPU 상주, SoA, 스텝 전체 CUDA Graph 1개, 커널 융합, 융합 MLP, bf16+fp32 누산, 아레나, 동기화 0, 결정성 모드, 플래그) + 금지 패턴.
- `cards.md`: 기록 형식, 조건 어휘 사용법, `fta:` 태그 규칙, 검사기·검토·audit 흐름.
- `verify.md`: L1–L4.
- `agents/module-agent.md`: 입력 = contract.yaml, spec.yaml, facts.json, 모듈 README, `tfa card <module>` 전문, 자기 기록 파일(init 된 상태). 규칙: 소유 파일 밖 수정 금지(계약 위반이 보이면 고치지 말고 `native/cards/<module>.contract-issue.md` 에 쓰고 멈춤), 카드를 처음부터 끝까지 순서대로 처리, 각 id 를 `applied`(위치+태그+플래그) 또는 `na`(조건+이유)로, 자동 na 도 하나씩 확인해 틀리면 뒤집기, 반환 전 `tfa card check <module>` PASS 와 자기 L1 CPU 테스트 PASS 필수. 측정 금지.
- `agents/card-reviewer.md`: 입력 = 조각 하나(`chunk-<n>.input.yaml`). 각 id 판정과 한 줄 근거, `fake-applied`(위치에 기법이 실제로 없음), `weak-applied`(이름만 맞고 효과 없음), `wrong-na`(조건이 이 프로젝트에 안 맞음). 코드를 고치지 않는다.
- `agents/repair-agent.md`: 입력 = audit 항목 또는 verify 실패 + 해당 모듈 소유 파일. 그 항목만 고치고 기록 갱신, `tfa card check` PASS.
- `workflow.md`, `domains/rl-env.md`, `domains/sim.md`, `commands/tfa.md` 를 새 흐름에 맞춤.
- [ ] Step 1 Failing tests (`plugin_manifests.rs` 확장): `skill_references_only_existing_tools`(SKILL.md·agents/*.md 의 모든 `tfa …`/`fta-prof …` 명령이 T0 등록 목록에 있음), `skill_flow_has_no_user_question_steps`, `module_agent_prompt_requires_card_check`, `measurement_appears_exactly_twice_in_flow`(SKILL.md 흐름에서 `fta-prof run` 이 baseline·final 두 곳뿐, 수리 재측정 문구 제외).
- [ ] Step 2–4 → Step 5 Commit `feat(skill): zero-question native rebuild flow with card-enforced module agents`

---

## 런타임 흐름 (G2 가 SKILL.md 에, H1 이 코드로 옮기는 것)

```
0 doctor+facts   tfa_doctor → (GPU/nvcc 없으면 안내 출력, CPU 경로로 계속)
1 baseline       tfa_baseline   ← fta-prof 1회: 속도 + 레퍼런스 병목 + spec + truth + rng (+ 측정 뒤 horizon)
2 sol            tfa_sol
3 design         설계 에이전트 1명: native/contract.yaml (커널·버퍼·순서·이벤트·플래그+기법 id·bound·sol_min_pct·l1_cases·modules.owns_files)
                 → tfa_contract_check (실패하면 contract 만 고침)
4 generate       tfa_native_new → tfa_facts → tfa_card_init ×7
5 build ×7 병렬  모듈 에이전트 7명(sim obs policy algo runner datapath verify), 각자 소유 파일만.
                 반환 조건: 자기 L1 CPU 테스트 PASS + tfa_card_check <m> PASS
5b review 병렬   모듈이 끝나는 대로 tfa card review-split → 검토자 에이전트(조각마다 1명, 동시) →
                 review-merge; 분쟁 항목은 그 모듈 빌더가 고치고 그 조각만 재검토
6 final 측정 1회 cargo build --release → fta-prof run --contract … --mode deep … -- native/run --fta-final
7 판정           tfa_verify (verify_out 비교) + tfa_card_audit (findings↔기록, sol_check)
8 repair         verify 실패 → tfa_bisect 로 원인 플래그 격리 → 해당 모듈 repair-agent
                 audit 항목 → 모듈별 repair-agent (병렬, 소유 파일 기준)
                 → tfa card check → 6 재실행. 최대 3회. 항상 "검증 통과 가장 빠른 판"을 남김
9 train-eq       tfa_train_eq --background
10 report        tfa_report --native
```

런타임 모듈 에이전트의 파일 소유(contract `modules` 기본값, `tfa native new` 가 만든다):

| 모듈 | 소유 | 비고 |
|---|---|---|
| sim | `native/sim/**`, `native/cards/sim.*` | 물리·적분·접촉, 엔진까지 새로 |
| obs | `native/obs/**`, `native/cards/obs.*` | 관측·보상·종료·리셋 |
| policy | `native/policy/**`, `native/cards/policy.*` | 융합 MLP 순/역전파 |
| algo | `native/algo/**`, `native/cards/algo.*` | 손실·GAE·옵티마이저 |
| runner | `native/runner/**`, `native/run`, `native/cards/runner.*` | 루프·CUDA Graph·스트림·NVTX `fta_step`·`--fta-final` |
| datapath | `native/datapath/**`, `native/cards/datapath.*` | 로깅·체크포인트·평가 비동기 |
| verify | `native/verify/**`, `native/cards/verify.*` | `--fta-verify`, `verify_out/` 기록, 결정성 모드 |
| 동결 | `native/contract.yaml`, `native/contract_gen.rs`, `native/fta-core/**`, `native/Cargo.toml`, `native/facts.json` | 바꿀 필요가 생기면 `contract-issue.md` → 설계 에이전트만 수정 후 해당 모듈 재개 |

---

## W2

### Task H1: `tfa go --flow native` 오케스트레이션

**Files:** `harness/src/agent_native.rs`, `harness/tests/flow_native.rs` (기존 `agent.rs` 의 `doctor`/`go` 는 읽기만, T0 가 `--flow native` 분기를 이미 이 모듈로 보냄)

**Interfaces:** `tfa go --flow native --project <dir> [--cpu] [--agents claude|stub:<dir>] [--max-parallel 10] [--max-repair 3]` — 위 런타임 흐름 0–10 을 그대로 실행. 에이전트는 `claude -p` 프로세스(프롬프트 = `agents/*.md` + 입력 파일 경로)로 동시 실행, 각 에이전트의 종료 뒤 하네스가 직접 `tfa card check`·L1 을 다시 돌려 확인(에이전트 말을 믿지 않음). `stub:<dir>` 은 에이전트 대신 디렉터리의 모듈 구현·기록·검토를 복사(파이프라인 기계 검사용). 진행 상태 `.tfa/flow.json`.
- [ ] Step 1 Failing tests(`--agents stub:` + 합성 픽스처, CPU): `flow_runs_measure_exactly_twice_without_failure`(fta-prof 호출 카운트 2), `flow_blocks_on_card_check_failure`(스텁 기록에 todo 1개 → 그 모듈만 재시도 요청), `flow_routes_audit_items_to_owner_module`, `flow_repairs_then_remeasures_once`, `flow_stops_after_max_repair_and_keeps_fastest_passing`.
- [ ] Step 2–4 → Step 5 Commit `feat(tfa): native rebuild flow orchestration`

## W3

### Task H2: 카트폴 PPO 끝-끝 수용 시험

**Files:** `examples/cartpole_ppo/**`(레퍼런스 = T0 픽스처 복사, `EXPECTED.md`), `harness/tests/fixtures/cartpole_native/**`(실제 실행 결과 동결본), `harness/tests/e2e_cartpole.rs`

- [ ] **Step 1: 실제 실행(GPU)** `tfa go --flow native --project examples/cartpole_ppo --agents claude`. 실행이 끝나면 `native/`, `native/cards/`, 검토 결과, `.tfa/` 를 `harness/tests/fixtures/cartpole_native/` 에 동결.
- [ ] **Step 2: 테스트 작성**
  - `e2e_cartpole_cpu`(항상): `--cpu --agents stub:fixtures/cartpole_native` → 빌드, L1·L2 PASS, `tfa card check --all` PASS, review-merge PASS, 보고서 존재.
  - `e2e_cartpole_gpu`(`#[ignore="gpu"]`): 같은 동결본을 GPU 로 → **끝 env-steps/s ≥ 10 × 처음 env-steps/s**, L1–L3 PASS, `audit.verdict == clean`, contract 커널 전부 `sol_check.pass`(아니면 실패 사유가 보고서에 있고 해당 기록이 판정형 na 로 검토 통과), 측정 호출 정확히 2회.
  - `e2e_cartpole_live`(`FTA_E2E=1` 일 때만): Step 1 을 실제 에이전트로 다시 돌려 같은 기준.
- [ ] **Step 3: Run** CPU 테스트 → PASS. GPU: `FTA_GPU_TESTS=1 cargo test --release --test e2e_cartpole -- --ignored`.
- [ ] **Step 4: Commit** `test: end-to-end native rebuild on CartPole PPO`

**전체 수용 기준:** 카트폴 e2e 에서 GPU 끝 속도 ≥ 처음 속도의 10배, L1–L3 PASS, 7개 모듈 `tfa card check` PASS, 검토 분쟁 0, audit clean, fta-prof 측정 호출 2회(수리 없을 때).

---

## Review Focus

1. 레퍼런스 난수는 여러 곳(numpy, torch, env reset)에서 쓰인다 → 기록 난수 주입으로 L1/L2 를 결정적으로 비교하고, 빠진 지점이 있으면 verify 가 **어느 site** 인지 말해야 한다. (C1, F1)
2. 혼돈 시뮬(접촉)은 맞게 짜도 K step 뒤 갈라진다 → L2 는 레퍼런스끼리 1-ulp 섭동으로 잰 지평 H 에서 분포 비교로 넘어간다. H 계산은 측정 뒤 replay 로(측정 오염 없음). (C1, C2, F1)
3. 에피소드 끝 시점이 다르다 → 주입 난수에서 자동 리셋 시점이 같아야 하고, 길이가 다른 에피소드 버퍼가 GAE 를 어긋나게 하면 안 된다. (A3, F1)
4. 툴체인 없음(사용자 머신에 nvcc·GPU 없음) → 기록·설계·생성·CPU L1 까지 끝내고 무엇을 못 쟀는지 보고. fta-prof 는 `--no-gpu`·`confidence` 로 표시. (B1, C2, H1)
5. 모듈 에이전트 하나가 계약을 어긴다(레이아웃·stride·dtype) → `contract_gen.rs` 컴파일 실패 또는 `contract check` 가 버퍼 이름과 양쪽 선언을 낸다. (D1, D2)
6. 에이전트가 기법을 건너뛴다 → init(전 id) + check(태그·위치·조건 기계 판정) + 독립 검토 + 끝 측정 audit + %SOL 의 다섯 겹. 어느 하나만으로 통과하지 않는다. (E1–E3, G2, H1)
7. 처음 측정이 기록 훅 때문에 느리게 재진다 → 훅은 phase=rec 에만, steady 통계는 measure step 만. (B1, C1)
