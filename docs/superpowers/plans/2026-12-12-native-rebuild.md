# Native Rebuild (v1: RL + Sim) Implementation Plan — 병렬 한 번에 실행판

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax. 이 계획은 **웨이브(wave) 단위로 병렬 실행**한다. 같은 웨이브 안의 레인(lane)은 서로 다른 에이전트가 동시에 맡고, 각 작업의 **소유 파일** 밖은 고치지 않는다(읽기는 자유).

## 원칙 (모든 작업자가 먼저 읽는다)

- **새로 설계하는 스킬이다.** 사용자가 "이 학습 빠르게 해줘"라고 하면, 레퍼런스(파이썬 RL+시뮬 학습 코드)는 "무엇을 계산하는가"와 정답을 알려 주는 자료로만 쓰고, Rust 호스트 + CUDA C++ 커널로 물리 엔진까지 처음부터 새로 설계해 짠다. 기존 코드를 고치거나 옮겨 적지 않는다.
- **에이전트는 유능하고 믿을 수 있는 엔지니어다.** 이 계획을 실행하는 에이전트도, 스킬이 런타임에 띄우는 모듈·수리 에이전트도 마찬가지다. 각 작업과 브리프는 **목표, 맥락, 완료 정의**만 준다. 내부 설계·순서·세부 구현은 작업자가 판단한다. 아래 인터페이스는 병렬 작업끼리 맞물리기 위한 약속이고, 그 밖은 자유다.
- **정확성 증명이 유일한 관문이다.** L1–L3 통과가 완료 조건, L4 는 뒤에서 돈다. 속도는 처음 1회·끝 1회 측정해 그대로 보고한다(고정 배수 합격선 없음). 이론 상한(SOL) 대비 % 는 보고 정보이며 수리 방향을 정하는 자료다.
- **막는 것은 두 가지뿐이다.**
  1. **범위 낮추기:** 최소판·단순판으로 줄이기, 카드 기법을 이유 없이 건너뛰기, 레퍼런스·프레임워크·외부 엔진으로 돌아가거나 감싸기(파이썬 호출, torch/JAX/MuJoCo 링크), 스텁·`unimplemented!`·`TODO`·대체 경로 남기기, "나중에/후속/v2"로 미루기, 문제를 줄여서 검증(레퍼런스보다 적은 환경·작은 네트워크·짧은 지평), 허용오차 완화.
  2. **고치기 버릇:** 레퍼런스 구조를 옮겨 적기 — 파이썬 루프를 한 줄씩 Rust 로 번역, 프레임워크 연산 하나당 커널 하나, CPU 가 매 스텝 개입하는 루프 유지.
- 막는 장치는 가볍고 기계적이다: **카드 전수 기록 + `tfa card check`**, **`tfa native lint`**(레퍼런스·프레임워크 의존과 스텁·단순판 표시 검출), **`tfa card audit`**(끝 측정 병목이 가리키는 기법이 "해당 없음"이나 누락이면 수리). 이 셋 말고 에이전트를 감시하는 절차는 두지 않는다.

**Scope:** v1 = RL + 시뮬, 카트폴 PPO(`harness/tests/fixtures/cartpole_ppo`)로 검증. v2 = LLM(사전학습·파인튜닝, 이 계획 범위 밖, 카드 `ontology/cards/v2.md`).

**Architecture:** 네 층.
1. `native/fta-core` — 미리 검증된 바닥 부품(아레나, CUDA Graph, Philox, 융합 MLP·옵티마이저 등). 생성 프로젝트에 소스째 복사(vendored).
2. `tools/fta-prof` — 처음·끝 측정. 처음 측정은 레퍼런스를 감싸 속도·병목을 재고, 같은 실행에서 shim 이 계산 명세·정답·난수를 기록한다(별도 해부 실행 없음). 끝 측정은 네이티브를 감싸 속도·SOL %·병목을 잰다.
3. 하네스 `tfa` — `baseline`, `sol`, `contract check`, `native new`, `facts`, `card init/check/audit`, `native lint`, `verify`, `bisect`, `train-eq`, `report --native`, `go --flow native`. 전부 MCP 도구로도 노출.
4. 스킬 문서 — 원칙을 맨 앞에 둔 질문 0회 흐름, 모듈·수리 에이전트 브리프.

**Tech Stack:** Rust 2021, cudarc 0.17 또는 직접 FFI, CUDA C++ (nvcc via `build.rs`, CUDA 13.4), cuBLASLt, CUB; 레퍼런스 쪽 기록은 Python 3 + numpy shim(`harness/shim/`); 텐서 교환은 safetensors.

**Specs:** `docs/superpowers/specs/2026-12-12-native-rebuild-design.md`(0절 원칙), `docs/superpowers/specs/2026-12-12-fta-prof-design.md`, `docs/FTA_PROF_CAPABILITIES.md`, `ontology/cards/README.md`.

---

## Global Constraints

- 스킬 산출물은 `<user project>/native/` (Cargo 워크스페이스). 레퍼런스 코드는 수정하지 않는다.
- 생성 코드에 PyTorch/JAX/TF 와 외부 물리 엔진(MuJoCo, Isaac, Box2D, Brax) 없음. 허용 벤더 라이브러리: cuBLAS/cuBLASLt/cuDNN/CUB/CUTLASS.
- 스킬 흐름에서 사용자 질문 0회. 측정은 처음 1회·끝 1회. 수리했을 때만 끝 측정을 다시 한다.
- 기본 수치: bf16 계산 + fp32 누산·마스터 가중치, 시뮬 상태 fp32(명세가 fp64 필요라고 표시하면 fp64).
- 허용오차는 `harness/src/numerics.rs` 그대로: fp64 1e-12, fp32 1e-6 / 4 ULP, bf16/fp16 1e-2, 정수 정확.
- 생성 코드의 최적화는 이름 붙은 플래그로 끌 수 있다(`FTA_OFF=<flag>[,<flag>]`) — 검증 실패 원인을 `tfa bisect` 로 찾기 위함.
- 첫 대상: Windows 11, RTX 5070 Ti sm_120 16 GB. `sm_80;sm_89;sm_90;sm_120` 로 컴파일. Linux 는 CI 빌드.
- GPU 테스트는 `#[ignore = "gpu"]` 로 표시하고 `FTA_GPU_TESTS=1` 로 돌린다(GPU 없는 CI 에서만 건너뜀, 이 머신에서는 작업마다 돌린다). CUDA 커널마다 Rust CPU 참조 구현 `*_cpu` 를 두어 CPU 에서도 맞는지 확인한다.
- 커밋: 저장소 기존 identity, 공동작성자 줄 없음. 작업 단위 커밋.
- 스킬·도구 텍스트는 영어, 사용자에게 출력하는 보고는 한국어.

## 측정 규칙 (fta-prof 설정값, 처음·끝 공통)

이 값은 측정 도구의 설정이지 합격선이 아니다.

| 항목 | 값 | 비고 |
|---|---|---|
| 측정 예산 `--budget` | 60 s | 측정 구간(phase=measure)부터 센다 |
| 기록 구간 상한 `--hold-budget` | 120 s | 정답·난수·명세 기록 구간. 넘으면 shim 이 그때까지 기록한 K 로 `DONE` 을 쓴다 |
| steady 정지 | warmup 5 step, window 20 step, CV ≤ 2 % | `tools/fta-prof/src/steady.rs` 기본값 |
| steady 미도달 | `stop: budget`, `confidence: low` 로 보고 | 다시 재지 않는다 |
| deep 패스(끝 측정만) | `--mode deep --top-k 3 --deep-budget 20` | 가장 오래 걸린 커널 3개만 |
| 다른 GPU 프로세스 | NVML 로 기록, `confidence: shared-gpu` | 측정은 계속 |
| step 경계 | GPU: NVTX `fta_step` / CPU 레퍼런스: `FTA_STEP_FILE` | |

- 처음 측정 = `fta-prof run --steps-file … --hold-until truth/DONE --hold-budget 120 --budget 60 --json -- python harness/shim/tfa_record.py -- <entry>`.
- 끝 측정 = `fta-prof run --contract native/contract.yaml --mode deep --top-k 3 --deep-budget 20 --hold-until verify_out/DONE --budget 60 --json -- native/run --fta-final`. 네이티브 바이너리는 `--fta-final` 에서 (1) 주입 난수·결정성 모드로 K step 돌며 `verify_out/` 기록 → `DONE`, (2) 정상 플래그로 학습 루프(NVTX `fta_step`).

## 범위 지키기 장치 (세 가지, 전부 기계적)

1. **카드 전수 기록 + `tfa card check`** — 모듈 에이전트는 자기 카드(`ontology/cards/<module>.md`)의 모든 id 를 `native/cards/<module>.record.yaml` 에 남긴다.
   - `applied`: `where: ["<path>:<line>", …]` (그 모듈 소유 파일 또는 vendored `fta-core` 안).
   - `na`: `cond: <조건 id>`(`ontology/cards/conditions.yaml` 어휘) + `reason:` 한 줄. 환경 정보로 판정 가능한 조건이면 `native/facts.json` 으로 참인지 확인한다.
   - 검사: 모든 id 가 덮였는지, `todo` 가 없는지, 모르는 id·중복이 없는지, `where` 파일·줄이 실제로 있는지, `cond` 가 어휘에 있고 판정 가능하면 참인지, 카드 해시(`card_sha`)가 현재 카드와 같은지.
2. **`tfa native lint`** — `native/` 전체(소스·`Cargo.toml`·`build.rs`·`native/run`)에서
   - 레퍼런스·프레임워크·외부 엔진 의존: `python`/`pyo3`/`pybind`/`libtorch`/`torch`/`jax`/`tensorflow`/`mujoco`/`isaac`/`box2d`/`brax` 링크·임포트·프로세스 실행, 레퍼런스 소스 경로 읽기, `FTA_TRUTH_DIR` 을 `--fta-verify`/`--fta-final` 검증 구간 밖에서 읽기.
   - 범위 낮추기 표시: `unimplemented!`, `todo!`, `TODO`, `FIXME`, `stub`, `simplified`, `minimal version`, `fallback`, `placeholder`, `for now`, `not yet`, `later` (주석·문자열 포함, 대소문자 무시). `fta-core` 의 CPU 참조 구현 `*_cpu` 는 테스트·검증용으로 허용.
   - 출력: `{file, line, rule, text}` 목록. 하나라도 있으면 실패.
3. **`tfa card audit`** — 끝 측정 fta-prof findings 의 기법 id 를 기록과 대조해, 기록에서 `na` 이거나 없는 id 를 가리키는 finding(severity ≥ 0.02)을 그 모듈의 수리 항목으로 만든다. `host-sync-in-loop`, `h2d-in-step`, `small-kernel-launch-bound`, `python-overhead` 같은 finding 은 고치기 버릇(CPU 개입 루프, 연산당 커널)의 흔적이기도 해서 같은 경로로 수리된다. 커널별 SOL % 표는 수리 에이전트의 맥락으로 함께 넘긴다(합격선 아님).

## 웨이브와 레인 한눈에

| 웨이브 | 레인(병렬) | 작업 | 선행 |
|---|---|---|---|
| W0 | 1명 | T0 뼈대·고정 인터페이스·픽스처 | 없음 |
| W1 | A native 바닥 | A1 → (A2 ∥ A3) | T0 |
| W1 | B fta-prof 확장 | B1 → B2 | T0 |
| W1 | C 레퍼런스 기록 | C1 → C2 | T0 (C2 는 B1 도) |
| W1 | D 계약·생성기 | D1 → D2 | T0 (D2 는 A3 도) |
| W1 | E 범위 지키기 | E1 → (E2 ∥ E3 ∥ E4) | T0 |
| W1 | F 검증 | F1 → F2, F3 은 F1 과 병렬 | T0 |
| W1 | G 보고·스킬 문서 | G1 ∥ G2 | T0 |
| W2 | 1명 | H1 `tfa go --flow native` | W1 전부 |
| W3 | 1명 | H2 카트폴 끝-끝 | H1 |

레인 안 `→` 는 같은 에이전트가 순서대로, `∥` 는 다른 에이전트가 동시에 해도 된다.

## 파일 소유표 (충돌 방지)

| 소유 작업 | 파일 |
|---|---|
| T0 (이후 동결, 바꿀 필요가 생기면 T0 소유자에게 요청) | `harness/src/main.rs`, `harness/src/mcp.rs`, `harness/src/{contract_types,card_types,facts_types}.rs`, `native/Cargo.toml`, `native/fta-core/{Cargo.toml,build.rs,src/lib.rs}`, `harness/tests/fixtures/cartpole_ppo/**`, `skills/training-fast-anything/{interfaces.md,contract.md}` |
| A1 | `native/fta-core/src/{arena,stream,graph,guard,types}.rs`, `kernels/common.cuh`, `tests/foundation.rs` |
| A2 | `native/fta-core/src/{rng,reduce,mlp,gemm}.rs`, `kernels/{philox.cuh,reduce.cu,fused_mlp.cu}`, `tests/math.rs` |
| A3 | `native/fta-core/src/{optim,loss,rollout,io}.rs`, `kernels/{optim.cu,loss.cu}`, `tests/train.rs` |
| A1·A2·A3 각자 | `native/fta-core/TECHNIQUES.<foundation|math|train>.yaml` |
| B1→B2 | `tools/fta-prof/**` (`fta-prof-model`·수집기 crate 제외) |
| C1 | `harness/shim/{tfa_record,tfa_replay}.py`, `harness/shim/tests/**` |
| C2 | `harness/src/{baseline,sol}.rs`, `harness/tests/baseline_sol.rs` |
| D1 | `harness/src/contract_check.rs`, `harness/tests/contract.rs` |
| D2 | `harness/src/native_new.rs`, `native/templates/rl_sim/**`, `harness/tests/native_new.rs` |
| E1 | `ontology/cards/conditions.yaml`, `harness/tests/conditions.rs` |
| E2 | `harness/src/{facts,card_record}.rs`, `harness/tests/card_check.rs` |
| E3 | `harness/src/card_audit.rs`, `harness/tests/card_audit.rs` |
| E4 | `harness/src/native_lint.rs`, `harness/tests/native_lint.rs` |
| F1→F2 | `harness/src/{verify,bisect}.rs`, `harness/tests/{verify,bisect}.rs` |
| F3 | `harness/src/train_eq.rs`, `harness/tests/train_eq.rs` |
| G1 | `harness/src/native_report.rs`, `harness/tests/native_report.rs` |
| G2 | `skills/training-fast-anything/{SKILL.md,workflow.md,native.md,verify.md,cards.md,spec.md}`, `skills/training-fast-anything/agents/**`, `skills/training-fast-anything/domains/{rl-env,sim}.md`, `commands/tfa.md`, `harness/tests/plugin_manifests.rs` |
| H1 | `harness/src/agent_native.rs`, `harness/tests/flow_native.rs` |
| H2 | `examples/cartpole_ppo/**`, `harness/tests/fixtures/cartpole_native/**`, `harness/tests/e2e_cartpole.rs` |

`ontology/cards/build_cards.py`, `card_map.yaml`, `<module>.md` 는 이 계획의 어떤 작업도 고치지 않는다(카드 분류는 별도로 진행 중).

---

## W0

### Task T0: 뼈대, 고정 인터페이스, 픽스처

**목표:** W1 작업들이 서로 기다리지 않고 동시에 시작할 수 있게, 공용 파일과 인터페이스를 한 번에 만들고 동결한다.

**내용:**
- `harness/src/main.rs` / `mcp.rs` 에 새 서브커맨드·MCP 도구를 전부 등록하고, 각각을 아직 비어 있는 모듈 파일(`baseline.rs`, `sol.rs`, `contract_check.rs`, `native_new.rs`, `facts.rs`, `card_record.rs`, `card_audit.rs`, `native_lint.rs`, `verify.rs`, `bisect.rs`, `train_eq.rs`, `native_report.rs`, `agent_native.rs`)의 `pub fn run(…) -> Res<Outcome>` 로 보낸다. 미구현 상태에서는 종료 코드 2 와 `"not built yet: <name>"` 을 낸다(W1 이 채운다).
  - CLI: `tfa baseline`, `tfa sol`, `tfa contract check`, `tfa native new`, `tfa native lint`, `tfa facts`, `tfa card init|check|audit` (기존 `tfa card <module>|coverage` 유지), `tfa verify`, `tfa bisect`, `tfa train-eq`, `tfa report --native`, `tfa go --flow native`.
  - MCP: `tfa_baseline`, `tfa_sol`, `tfa_contract_check`, `tfa_native_new`, `tfa_native_lint`, `tfa_facts`, `tfa_card_init`, `tfa_card_check`, `tfa_card_audit`, `tfa_verify`, `tfa_bisect`, `tfa_train_eq`, `tfa_report`.
- `contract_types.rs` — `Contract { dims, buffers, kernels, order, events, flags, l1_cases, modules }`; `Buffer { name, shape, dtype, layout, owner_module, readers, lifetime }`; `Kernel { name, module, stream, reads, writes, launch, flops?, bytes?, bound? }` (`name/reads/writes/flops/bytes` 는 `tools/fta-prof/src/contract.rs` 가 읽는 필드와 같은 이름·의미); `Flag { name, module, technique_ids }`; `Event { after, before }`; `L1Case { module, inputs, expect }`; `ModuleDecl { dir, owns_files }`. 로드·저장만.
- `card_types.rs` — `Record { module, card_sha, entries }`, `Entry { id, status: applied|na|todo, where_: Vec<String>, cond: Option<String>, reason: Option<String> }`, `AuditItem { kind: finding-vs-na|finding-vs-missing, module, technique_id, finding, kernel?, evidence }`, `LintHit { file, line, rule, text }`.
- `facts_types.rs` — `Facts` 키: `gpu_name, sm, sm_count, vram_gb, numa_nodes, cpu_cores, os, has_nvcc, has_gpu, multi_gpu, n_env, obs_dim, act_dim, act_kind, net_hidden_max, has_conv, has_rnn, has_contacts, has_images, uses_dataloader, algo, state_dtype`.
- `skills/training-fast-anything/interfaces.md` — 위 스키마, fta-prof 새 플래그(B1)와 `summary.json` 새 필드(B1·B2), 네이티브 바이너리 약속(`--fta-final`, `--fta-verify`, `FTA_TRUTH_DIR`, `FTA_RNG_DIR`, `FTA_OFF`, `verify_out/*.safetensors`, `verify_out/DONE`, NVTX `fta_step`), `.tfa/` 배치. W1 의 계약 문서.
- `skills/training-fast-anything/contract.md` — contract 작성 안내(설계 에이전트용).
- `native/` 워크스페이스와 `fta-core` 뼈대: `lib.rs` 에 모든 모듈 선언, `build.rs` 는 `kernels/*.cu` 가 없으면 건너뜀.
- 픽스처 `harness/tests/fixtures/cartpole_ppo/`: `reference.py`(numpy CartPole + numpy PPO, `--seed --n-env --iters`), 완성 `contract.yaml`(커널 `sim_step`, `observe_reward_reset`, `policy_fwd`, `policy_bwd`, `gae`, `ppo_loss`, `adamw`), `facts.json`.

**완료 정의:** 세 워크스페이스(harness, native, tools)가 빌드되고 기존 테스트가 전부 통과한다. 새 테스트 `new_subcommands_registered`, `contract_fixture_roundtrip`, `fta_prof_reads_fixture_contract`(fta-prof `Contract::load` + 모든 커널 `expected()` Ok) 통과. `interfaces.md` 만 읽고 W1 작업을 시작할 수 있다.
- [ ] 실패하는 테스트 작성 → 구현 → `cargo test`(harness), `cargo check`(native), `cargo test -p fta-prof`(tools) 통과 → Commit `chore(native): scaffold, frozen interfaces, cartpole fixture`

---

## W1 (병렬)

### Lane A — `native/fta-core` 바닥 부품

공통: 커널마다 Rust CPU 참조 `*_cpu`. 각 파트는 자기가 구현한 기법 id 와 위치를 `TECHNIQUES.<part>.yaml`(`- {id, where: [path:line]}`)에 남겨, 모듈 에이전트가 카드 기록에서 vendored 위치를 인용할 수 있게 한다.

#### Task A1: arena, stream/event, CUDA Graph, guard
**목표:** 생성 코드가 루프 안 할당 0·호스트 동기화 0·스텝 전체 그래프 1개를 기본으로 쓸 수 있는 바닥.
**인터페이스:** `Ctx::new(device)`(GPU 없으면 CPU 모드), `Ctx::stream(name) -> Stream`, `Stream::record() -> Event`, `Stream::wait(&Event)`; `Arena::new(ctx, bytes)`, `Arena::alloc<T>(name, len, align) -> Buf<T>`, `Arena::freeze()`, `Arena::layout()`; `Graph::capture(stream, f)`, `Graph::launch(stream)`; `guard::step_scope()`(디버그 빌드에서 범위 안 동기화·D2H·할당 시 위치와 함께 panic); `fta_core_build::compile_cuda(files, archs)`.
**완료 정의:** `arena_offsets_aligned_and_named`, `arena_alloc_after_freeze_errors`, `guard_panics_on_sync_in_step`, `graph_replays_kernel`(gpu) 통과.
- [ ] 테스트 → 구현 → `cargo test -p fta-core` + `FTA_GPU_TESTS=1 … -- --ignored` 통과 → Commit `feat(native): fta-core arena, streams, graph capture, step guard`

#### Task A2: RNG, reduce/scan, fused MLP, GEMM (A1 뒤, A3 와 병렬)
**인터페이스:** `Philox::new(seed)`, device `philox4x32`, `Philox::uniform_cpu` 장치와 비트 동일; `InjectedRng`(기록 난수 + 커서, Philox 와 같은 호출면, 플래그 `rng_injected`); `reduce_sum(stream, x, out, deterministic)`; `scan_discounted(stream, rewards, dones, values, gamma, lam, adv_out, ret_out, n_env, t_len)`; `FusedMlp::{new, forward, backward}`(작은 MLP 는 전 층 한 커널, 큰 층은 `gemm_lt`); `gemm_lt(…, epilogue)`.
**완료 정의:** `philox_cpu_matches_known_vector`(Random123 KAT), `gae_scan_matches_cpu_loop`, `fused_mlp_matches_cpu_reference`(CPU + gpu), `deterministic_reduce_bitwise_repeatable` 통과.
- [ ] 테스트 → 구현 → 통과 → Commit `feat(native): philox/injected rng, deterministic reduce, GAE scan, fused MLP, cublasLt`

#### Task A3: 옵티마이저, 손실, 롤아웃 골격, 비동기 IO (A1 뒤, A2 와 병렬)
**인터페이스:** `FusedAdamW::step`(전역 노름 클립 포함 멀티텐서 1커널, lr 장치 스칼라), `Muon::step`, `ppo_loss(…)`(adv 정규화 커널 안), `Rollout<E: EnvKernels, P: PolicyKernels>::{step_all, collect}` → SoA `RolloutBuf`, done 마스크 자동 리셋;
`trait EnvKernels { fn reset(&self, s:&Stream, mask:&Buf<u8>); fn step(&self, s:&Stream, act:&Buf<f32>, rew:&Buf<f32>, done:&Buf<u8>); fn observe(&self, s:&Stream, obs:&Buf<f32>); }`
`trait PolicyKernels { fn act(&self, s:&Stream, obs:&Buf<f32>, act:&Buf<f32>, logp:&Buf<f32>, val:&Buf<f32>); }`
`AsyncLog::push`, `AsyncCkpt::save`(핀 메모리 스테이징 + 백그라운드 스레드, safetensors).
**완료 정의:** `adamw_matches_cpu_formula`, `ppo_loss_matches_cpu`, `rollout_autoreset_timing`, `async_log_no_sync_in_step` 통과.
- [ ] 테스트 → 구현 → 통과 → Commit `feat(native): fused AdamW/Muon, PPO loss, rollout skeleton, async log/ckpt`

### Lane B — `tools/fta-prof` 확장 (B1 → B2)

#### Task B1: 처음 측정용 기능
**목표:** GPU 를 안 쓰는 레퍼런스도 한 번의 실행으로 정답 기록과 속도 측정을 같이 할 수 있게.
**인터페이스:** `--steps-file <path>`(대상이 `<rec|measure> <t_ns>` 줄을 덧붙임, `rec` step 은 통계 제외), `--hold-until <path>` + `--hold-budget <s>`(그 파일 전에는 대상을 멈추지 않음, `--budget` 은 그 뒤부터), `--env-per-step <n>`. `summary.json` 새 필드: `steps.per_s`, `steps.env_per_s`, `measurement.stop`, `measurement.confidence`(`ok|low|shared-gpu`), `measurement.hold_s`, `gpu_other_processes`.
**완료 정의:** `steps_file_drives_steady_stop`, `hold_until_prevents_early_kill`, `budget_without_steady_marks_low_confidence`, `summary_under_8kb_with_new_fields` 통과.
- [ ] 테스트 → 구현 → `cargo test -p fta-prof` 통과 → Commit `feat(fta-prof): steps-file, hold-until, env-steps/s, confidence`

#### Task B2: 끝 측정용 기능 — 모듈 귀속과 커널별 SOL 표
**목표:** 끝 측정 결과를 모듈 단위로 읽을 수 있게.
**인터페이스:** contract 커널의 `module`, `bound` 를 읽어 모든 finding 의 evidence 에 `module=<m>` 을 붙인다. `summary.json` 새 필드 `sol_table: [{kernel, module, bound, bw_pct, flops_pct, launched}]`(정보용, 합격 판정 없음).
**완료 정의:** `findings_carry_module`, `sol_table_lists_every_contract_kernel`, 기존 `all_technique_ids_exist_in_card_map` 통과.
- [ ] 테스트 → 구현 → 통과 → Commit `feat(fta-prof): module attribution and per-kernel SOL table`

### Lane C — 처음 측정 1회

#### Task C1: shim — 명세·정답·난수를 같은 실행에서 기록
**인터페이스:** `python tfa_record.py --out .tfa/baseline --k 64 -- <entry argv>`. 처음 K step 은 기록 구간(훅으로 `spec.yaml` — state·`rng_sites`·`step_fns`·하이퍼파라미터·`algo_guess`·`fp32_ok`, `truth/seed0.safetensors`, `rng/seed0.safetensors`) 후 `truth/DONE`, 훅 해제. 이후 측정 구간에서 step 마다 `FTA_STEP_FILE` 에 `measure <t_ns>`. `tfa_replay.py --rng … [--perturb-ulp 1]` 은 기록 난수 주입 재실행(측정 아님, 주입 확인과 발산 지평 H 계산용).
**완료 정의:** 카트폴 픽스처에서 `spec_has_cartpole_state`, `truth_done_written_before_measure_steps`, `replay_with_recorded_rng_is_identical`, `steps_file_has_rec_then_measure` 통과.
- [ ] 테스트 → 구현 → 통과 → Commit `feat(shim): one-run spec+truth+rng recording and replay`

#### Task C2: `tfa baseline` + `tfa sol` (C1·B1 뒤)
**인터페이스:** `tfa baseline --entry "<cmd>"` → fta-prof 를 **한 번** 실행(측정 규칙 표의 처음 측정 명령)해 `.tfa/baseline/{prof/, spec.yaml, truth/, rng/, speed.json}`, 이어서 replay 로 `truth/horizon.json`. `tfa sol --spec … [--contract …] --gpu auto` → `.tfa/sol.json`(스텝당 FLOPs·바이트, 장치 피크 표, env-step 당 하한, 이론상 최대 배수).
**완료 정의:** `baseline_spawns_reference_once`, `baseline_outputs_complete`, `sol_cartpole_bytes_bound` 통과.
- [ ] 테스트 → 구현 → 통과 → Commit `feat(tfa): one-shot baseline via fta-prof and speed-of-light bound`

### Lane D — 계약과 생성기

#### Task D1: `tfa contract check`
**목표:** 병렬 모듈 작업이 맞물리는지 설계 단계에서 확인.
**검사:** 버퍼 소유 모듈 1개, 읽는 버퍼는 `order` 상 앞에서 쓰였거나 persistent, 스트림을 건너는 읽기에 event, 플래그 기법 id 가 `ontology/index.json` 에 존재, 모듈 `owns_files` 가 서로 겹치지 않음.
**완료 정의:** `rejects_two_owners`, `rejects_missing_event`(오류에 두 커널과 버퍼 이름), `rejects_unknown_technique`, `rejects_overlapping_module_files`, `accepts_cartpole_fixture` 통과.
- [ ] 테스트 → 구현 → 통과 → Commit `feat(tfa): contract checker`

#### Task D2: `tfa native new` + 템플릿 (D1·A3 뒤)
**인터페이스:** `tfa native new --spec … --contract … --out native/` — fta-core 소스 복사, 7개 모듈 crate(`sim obs policy algo runner datapath verify`)의 빈 자리(모듈 경계 README + A3 트레이트 시그니처만, 본문은 모듈 에이전트가 채움 — 생성 직후 상태라 `native lint` 는 아직 실패하는 게 정상), `src/contract_gen.rs`(contract 버퍼를 정확한 모양·dtype 구조체로, 잘못 쓰면 컴파일 실패), `native/run`(`--fta-final`, `--fta-verify`), `native/cards/`.
**완료 정의:** `native_new_compiles_skeleton`, `wrong_dtype_fails_to_compile`, `vendored_core_identical` 통과.
- [ ] 테스트 → 구현 → 통과 → Commit `feat(tfa): native project generator from contract`

### Lane E — 범위 지키기

#### Task E1: 적용 조건 어휘 `ontology/cards/conditions.yaml`
**목표:** "해당 없음"을 짧고 확인 가능한 이유로 남길 수 있게.
**내용:** 조건 id → `{predicate: "<facts 식>" | null, text}`. 예: `cpu-host-only`(`has_gpu`), `multi-gpu-only`(`!multi_gpu`), `multi-socket-only`(`numa_nodes == 1`), `conv-only`(`!has_conv`), `rnn-only`(`!has_rnn`), `contact-only`(`!has_contacts`), `image-only`(`!has_images`), `dataloader-only`(`!uses_dataloader`), `discrete-only`/`continuous-only`, `large-gemm-only`(`net_hidden_max <= 256`), `hw-feature:<f>`, `framework-only`(프레임워크 안에서만 의미), `superseded-by:<id>`(그 id 가 같은 기록에서 `applied`), `other`(predicate 없음, 이유 필수).
**완료 정의:** `conditions_parse`, `predicates_use_only_facts_keys` 통과.
- [ ] 테스트 → 작성 → 통과 → Commit `feat(cards): applicability condition vocabulary`

#### Task E2: `tfa facts`, `tfa card init`, `tfa card check` (E1 뒤)
**인터페이스:** `tfa facts --spec … --contract … --out native/facts.json`(기존 `doctor` + 명세 + contract); `tfa card init <module>` → 카드의 모든 id 를 `todo` 로 둔 기록 + `card_sha`; `tfa card check <module>|--all` → 「범위 지키기 장치」 1번 검사, 실패 시 `{id, problem}` 목록.
**완료 정의:** `init_covers_every_card_id`, `check_fails_on_missing_id`, `check_fails_on_todo`, `check_fails_on_missing_where_location`, `check_fails_on_unknown_cond`, `check_fails_when_predicate_false`, `check_fails_on_stale_card_sha`, `check_passes_on_complete_record` 통과.
- [ ] 테스트 → 구현 → 통과 → Commit `feat(tfa): facts, card records and coverage check`

#### Task E3: `tfa card audit` (E1 뒤)
**인터페이스:** `tfa card audit --prof .tfa/final/prof --records native/cards --out .tfa/audit.json` — 「범위 지키기 장치」 3번. finding 의 `module=` 이 없으면 그 기법의 card_map 모듈 전부를 본다. 출력: 모듈별 `AuditItem` 목록 + `verdict: clean|repair` + 수리 맥락으로 쓸 `sol_table` 사본.
**완료 정의:** `finding_on_na_technique_triggers_repair`, `finding_on_missing_id_triggers_repair`, `tiny_findings_ignored`, `clean_when_findings_point_to_applied` 통과.
- [ ] 테스트 → 구현 → 통과 → Commit `feat(tfa): audit final profile against card records`

#### Task E4: `tfa native lint` (E1 뒤, 실제로는 T0 만 있으면 됨)
**인터페이스:** `tfa native lint [--root native/]` — 「범위 지키기 장치」 2번. 출력 `LintHit` 목록, 없으면 PASS.
**완료 정의:** `flags_python_spawn`, `flags_torch_link_in_build_rs`, `flags_unimplemented_and_todo`, `flags_simplified_fallback_comments`, `flags_truth_read_outside_verify`, `allows_fta_core_cpu_reference`, `clean_on_fixture_native` 통과.
- [ ] 테스트 → 구현 → 통과 → Commit `feat(tfa): native lint for scope-lowering and reference/framework dependence`

### Lane F — 검증 (관문)

#### Task F1: `tfa verify` L1–L3 → F2 `tfa bisect`
**인터페이스:** `tfa verify --out-dir verify_out --truth .tfa/baseline/truth --contract native/contract.yaml --layers L1,L2,L3` — 끝 측정이 쓴 `verify_out/` 을 비교만(별도 실행 없음). `--run <bin>` 이면 `--fta-verify` 로 직접 실행(수리·bisect 용). L1 은 `l1_cases` 를 dtype 허용오차로, L2 는 지평 H 까지 정확 비교 후 분포 비교, L3 는 보상·에피소드 길이·명세 불변량 KS(p ≥ 0.01). 출력 `.tfa/verify.json`, 불일치가 주입 안 된 난수 지점이면 그 `rng_site` 를 지목. `tfa bisect --run <bin> --flags all` — `FTA_OFF` 이분 탐색으로 최소 실패 플래그 집합과 "검증 통과 가장 빠른 판".
**완료 정의:** `l1_reports_first_mismatch_with_buffer_name`, `l2_horizon_switches_to_distribution`, `l3_detects_reward_shift`, `unreplayed_rng_site_named`, `bisect_finds_single_bad_flag` 통과.
- [ ] 테스트 → 구현 → 통과 → Commit `feat(tfa): layered verify (L1-L3) and flag bisect`

#### Task F3: `tfa train-eq` (L4, 백그라운드, F1 과 병렬)
**인터페이스:** `tfa train-eq --native-cmd … --reference-cmd …|--reference-logs <dir> --seeds 3 --metric <name> --samples N --delta 0.05 --background` → `.tfa/train_eq.json`(같은 샘플 수 비열등 판정 + 같은 벽시계 비교). 레퍼런스 실행은 끝 측정이 끝난 뒤 낮은 우선순위로. 실패 시 numerics/algorithm 플래그로 제한한 `tfa bisect`.
**완료 정의:** `noninferior_pass_when_within_delta`, `noninferior_fail_when_worse`, `reference_logs_csv_parsed`, `waits_for_final_profile` 통과.
- [ ] 테스트 → 구현 → 통과 → Commit `feat(tfa): training-outcome equivalence (L4)`

### Lane G — 보고와 스킬 문서

#### Task G1: `tfa report --native`
**목표:** 속도와 정확성을 정직하게 한 장으로.
**내용:** `.tfa/REPORT.md`(한국어) + `report.json`: 처음·끝 env-steps/s 와 배수(`fta-prof diff` 포함), `sol.json` 대비 %, 커널별 SOL 표, 측정 신뢰도, L1–L3 결과와 L4 상태, 모듈별 적용·해당없음 수(조건별), lint·audit 결과, 꺼진 플래그, 빌드·실행법. 느려졌으면 느려졌다고 쓴다.
**완료 정의:** `report_contains_speedup_and_sol`, `report_marks_unverified_when_l1_fails`, `report_shows_low_confidence_measurement`, `report_states_slowdown_plainly` 통과.
- [ ] 테스트 → 구현 → 통과 → Commit `feat(tfa): native rebuild report`

#### Task G2: 스킬 문서와 에이전트 브리프
**목표:** 스킬을 읽는 에이전트가 처음부터 "새로 설계하는 일"로 받아들이고, 범위를 낮추지 않게.
**내용:** `SKILL.md`·`workflow.md` 는 원칙과 새 흐름으로 이미 다시 쓰여 있다(이 계획 개정 때). G2 는 W1 에서 확정된 명령·옵션에 맞춰 다듬고 아래를 추가한다.
- `native.md`: 설계 기본값(GPU 상주, SoA, 스텝 전체 CUDA Graph, 커널 융합, 융합 MLP, bf16+fp32 누산, 아레나, 동기화 0, 결정성 모드, 플래그).
- `cards.md`: 기록 형식, 조건 어휘, card check·native lint·card audit.
- `spec.md`(계산 명세 형식), `verify.md`(L1–L4).
- `agents/module-agent.md` — 브리프: **목표**(이 모듈을 계약서에 맞춰 처음부터 새로 설계·구현하고, 카드의 모든 기법을 검토해 맞는 것은 전부 넣는다), **맥락**(contract.yaml, spec.yaml, facts.json, 모듈 README, `tfa card <module>`, init 된 기록, vendored fta-core 와 `TECHNIQUES.*.yaml`, 원칙의 범위 낮추기·고치기 정의), **완료 정의**(자기 L1 테스트 통과, `tfa card check <module>` 통과, `tfa native lint` 에 자기 파일 0건). 계약을 바꿔야 하면 `native/cards/<module>.contract-issue.md` 에 적는다.
- `agents/repair-agent.md` — 브리프: 목표(audit 항목 또는 verify 실패 해결), 맥락(항목, 소유 파일, SOL 표, fta-prof 요약), 완료 정의(해당 항목 해소 + card check + lint).
- `domains/rl-env.md`, `domains/sim.md`, `commands/tfa.md` 를 새 흐름에 맞춤.
**완료 정의:** `plugin_manifests.rs` 확장 테스트 `skill_states_rebuild_principle_first`(SKILL.md 본문 첫 섹션이 원칙), `skill_references_only_existing_tools`, `skill_flow_has_no_user_question_steps`, `briefs_have_goal_context_done` 통과.
- [ ] 테스트 → 작성 → 통과 → Commit `feat(skill): native rebuild flow and agent briefs`

---

## 런타임 흐름 (SKILL.md 에 있고, H1 이 코드로 돌리는 것)

```
0 doctor+facts   tfa_doctor (GPU·nvcc 없으면 안내만 하고 CPU 경로로 계속)
1 baseline       tfa_baseline — fta-prof 1회: 속도·병목 + 계산 명세 + 정답 + 난수
2 sol            tfa_sol
3 design         설계 에이전트: native/contract.yaml → tfa_contract_check
4 generate       tfa_native_new → tfa_facts → tfa_card_init ×7
5 build ×7 병렬  모듈 에이전트 7명(sim obs policy algo runner datapath verify), 각자 소유 파일만.
                 완료 정의: 자기 L1 통과 + tfa_card_check <m> + tfa_native_lint 자기 파일 0건
6 final 측정 1회 cargo build --release → fta-prof run … -- native/run --fta-final
7 판정           tfa_verify (관문) + tfa_card_audit + tfa_native_lint 전체
8 repair         verify 실패 → tfa_bisect → 해당 모듈 수리 에이전트
                 audit 항목 → 해당 모듈 수리 에이전트(병렬)
                 → 6 다시. 항상 "검증 통과 가장 빠른 판"을 남긴다. 3회로도 안 풀리면 미해결 항목을 보고서에 적고 끝낸다
9 train-eq       tfa_train_eq --background
10 report        tfa_report --native
```

런타임 모듈 소유(`tfa native new` 가 contract `modules` 로 만든다):

| 모듈 | 소유 | 범위 |
|---|---|---|
| sim | `native/sim/**`, `native/cards/sim.*` | 물리·적분·접촉, 엔진까지 새로 |
| obs | `native/obs/**`, `native/cards/obs.*` | 관측·보상·종료·리셋 |
| policy | `native/policy/**`, `native/cards/policy.*` | 정책·가치 네트워크 순/역전파 |
| algo | `native/algo/**`, `native/cards/algo.*` | 손실·GAE·옵티마이저 |
| runner | `native/runner/**`, `native/run`, `native/cards/runner.*` | 루프·CUDA Graph·스트림·NVTX·`--fta-final` |
| datapath | `native/datapath/**`, `native/cards/datapath.*` | 로깅·체크포인트·평가 비동기 |
| verify | `native/verify/**`, `native/cards/verify.*` | `--fta-verify`, `verify_out/`, 결정성 모드 |
| 동결 | `native/contract.yaml`, `contract_gen.rs`, `native/fta-core/**`, `native/Cargo.toml`, `native/facts.json` | 바꿀 필요는 `contract-issue.md` → 설계 에이전트 |

---

## W2

### Task H1: `tfa go --flow native`
**목표:** 위 런타임 흐름 0–10 을 사람 개입 없이 끝까지 돌린다.
**인터페이스:** `tfa go --flow native --project <dir> [--cpu] [--agents claude|stub:<dir>] [--max-parallel 10]`. 에이전트는 `claude -p`(프롬프트 = `agents/*.md` 브리프 + 입력 경로)로 동시 실행. 각 에이전트가 끝나면 흐름의 다음 단계로 `tfa card check`·`tfa native lint`·L1 을 돌려 결과를 다음 단계 입력으로 쓴다(실패면 같은 에이전트에 그 출력을 넘겨 이어서 하게 함). `stub:<dir>` 은 에이전트 대신 디렉터리의 결과물을 복사(흐름 기계 시험용). 진행 상태 `.tfa/flow.json`.
**완료 정의:** `flow_measures_exactly_twice_without_repair`, `flow_returns_card_check_failure_to_same_agent`, `flow_routes_audit_items_to_owner_module`, `flow_repairs_then_remeasures`, `flow_keeps_fastest_passing_build` 통과(CPU, stub).
- [ ] 테스트 → 구현 → 통과 → Commit `feat(tfa): native rebuild flow orchestration`

## W3

### Task H2: 카트폴 PPO 끝-끝
**목표:** 실제 에이전트로 전체 흐름을 돌려 결과를 확인하고, 그 결과를 회귀 픽스처로 남긴다.
- [ ] **Step 1:** `tfa go --flow native --project examples/cartpole_ppo --agents claude`(GPU). 결과물(`native/`, 기록, `.tfa/`)을 `harness/tests/fixtures/cartpole_native/` 에 동결.
- [ ] **Step 2: 테스트**
  - `e2e_cartpole_cpu`: `--cpu --agents stub:fixtures/cartpole_native` → 빌드, L1·L2 통과, `card check --all` 통과, `native lint` 0건, 보고서 존재.
  - `e2e_cartpole_gpu`(`#[ignore="gpu"]`): 같은 동결본 GPU 실행 → L1–L3 통과, `card check --all` 통과, `native lint` 0건, audit clean, 보고서에 처음·끝 속도와 SOL % 가 실제 측정값으로 있음.
  - `e2e_cartpole_live`(`FTA_E2E=1`): Step 1 을 실제 에이전트로 다시 돌려 같은 기준.
- [ ] **Step 3:** CPU 테스트 통과, `FTA_GPU_TESTS=1 cargo test --release --test e2e_cartpole -- --ignored` 통과 → Commit `test: end-to-end native rebuild on CartPole PPO`

**전체 완료 정의:** 카트폴에서 L1–L3 통과(관문), 7개 모듈 card check 통과, native lint 0건, audit clean, 보고서에 처음·끝 속도와 SOL % 가 정직하게 적혀 있음. 속도 수치는 결과로 보고할 뿐 합격 조건이 아니다.

---

## Review Focus

1. 레퍼런스 난수는 여러 곳에서 쓰인다 → 기록 난수 주입으로 L1/L2 를 결정적으로 비교하고, 빠진 지점이 있으면 verify 가 어느 site 인지 말한다. (C1, F1)
2. 혼돈 시뮬은 맞게 짜도 K step 뒤 갈라진다 → L2 는 레퍼런스끼리 1-ulp 섭동으로 잰 지평 H 뒤 분포 비교로 넘어간다. H 는 측정 뒤 replay 로 계산. (C1, C2, F1)
3. 에피소드 끝 시점이 다르다 → 주입 난수에서 자동 리셋 시점이 같아야 하고, 길이가 다른 에피소드가 GAE 를 어긋나게 하면 안 된다. (A3, F1)
4. 사용자 머신에 nvcc·GPU 가 없다 → 기록·설계·생성·CPU L1 까지 끝내고 무엇을 못 쟀는지 보고한다. (B1, C2, H1)
5. 계약 위반(레이아웃·dtype) → `contract_gen.rs` 컴파일 실패 또는 `contract check` 가 버퍼 이름과 양쪽 선언을 낸다. (D1, D2)
6. 범위 낮추기·고치기 버릇 → card check(전수 기록), native lint(의존·스텁·단순판 표시), card audit(측정이 가리킨 기법이 해당없음·누락). 장치는 이 셋뿐이고 그 밖은 에이전트 판단을 믿는다. (E1–E4, G2, H1)
7. 처음 측정이 기록 훅 때문에 느리게 재진다 → 훅은 기록 구간에만, steady 통계는 measure step 만. (B1, C1)
