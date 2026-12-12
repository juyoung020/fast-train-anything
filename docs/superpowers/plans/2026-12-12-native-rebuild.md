# Native Rebuild (v1: RL + Sim) Implementation Plan — 구조로 이끄는 판

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax. **웨이브(wave) 단위로 병렬 실행**한다. 같은 웨이브의 레인(lane)은 서로 다른 에이전트가 동시에 맡고, 각 작업은 **소유 파일** 밖을 고치지 않는다(읽기는 자유).
>
> 근거 문서: `docs/research/how-top-engineers-build.md` 3부 권고 R1–R12(사용자 승인 2026-12-12). 각 작업에 해당 권고 번호를 붙였다.

## 원칙

- **처음부터 새로 설계하는 스킬이다.** 레퍼런스(파이썬 RL+시뮬 학습 코드)는 계산 명세(`spec.yaml`)와 정답 데이터를 뽑는 데만 쓴다. 출력은 Rust 호스트 + CUDA C++ 커널로 물리 엔진까지 새로 짠 프로그램이다.
- **규칙이 아니라 구조로 이끈다.** 옳은 길이 가장 쉬운 길이 되게 만든다.
  - 모듈 에이전트는 레퍼런스 코드를 보지 않는다. 명세와 정답 데이터만 본다(R1).
  - `tfa native new` 가 빠른 구조(아레나, SoA 버퍼, 스트림, 그래프 캡처 러너)가 이미 박힌 골격을 생성하고, 에이전트는 커널 칸만 채운다(R2).
  - 기법 대부분은 작은 기반 부품 어휘 안에 들어 있어 부품을 쓰면 적용된다. 빠진 것은 끝 측정의 SOL 격차로 드러나 수리된다. 접촉 처리·적분기처럼 시뮬 고유의 선택은 칸 옆 메뉴로 준다(R3, R6).
  - 계약서가 Rust 타입·CUDA 헤더·런치 래퍼를 생성한다. 모듈 경계 어긋남은 컴파일 에러다(R4).
  - 범위 낮추기는 적대적 검증기가 떨어뜨린다(R5).
- **에이전트는 유능하고 믿을 수 있는 엔지니어다.** 역할은 플래너(설계)·워커(모듈)·저지(하네스)(R7). 브리프는 목표·맥락·완료 정의와 완성 예제 하나(R10).
- **훅은 예외가 없는 불변식에만 쓴다(R9):** 레퍼런스·정답·허용오차·상태 파일·생성 파일을 고치지 않는다, 워커는 레퍼런스를 읽지 않는다, 워커의 Stop 은 빌드 + 자기 L1 이 통과해야 끝난다.
- **완료 표시는 하네스만 한다(R11).** `native/status.json` 의 `pass` 는 `tfa verify` 만 쓴다.
- **정확성 증명이 관문이다.** L1–L3 통과가 완료, L4 는 뒤에서 돈다. 속도는 처음 1회·끝 1회 재서 정직하게 보고한다(고정 배수 없음). SOL 은 보고 정보이자 수리 방향.
- **하네스 출력은 짧게, 에러는 다음 행동을 담는다(R8).** 스킬은 평가 세트로 다듬는다(R12).

**Scope:** v1 = RL + 시뮬, 카트폴 PPO 로 검증. v2 = LLM(범위 밖, 카드 `ontology/cards/v2.md`).

**Architecture:**
1. `native/fta-core` — 작은 부품 어휘(타일 로드/스토어, 리덕션, 스캔, Philox, 융합 MLP 타일, 융합 옵티마이저, PPO 손실/GAE, smem 페이지) + 바닥(아레나, 스트림, 그래프) + **러너 템플릿**(그래프 캡처 러너, 검증 하니스, 오라클 섞기). 부품마다 패리티 테스트·마이크로벤치·내장 기법 id 목록.
2. `tools/fta-prof` — 처음·끝 측정, 모듈 귀속, 커널별 SOL 표.
3. 하네스 `tfa` — `baseline`, `sol`, `spec ask`, `contract check`, `native new`, `verify`, `bisect`, `card audit`, `card coverage`, `native lint`, `hook`, `train-eq`, `report --native`, `go --flow native`, `eval`.
4. 플러그인 훅 — `hooks/hooks.json` → `tfa hook pre-tool-use|stop`.
5. 스킬 — 지도 + 완료 정의 + 완성 예제 `examples/cartpole-native/`.

**Tech Stack:** Rust 2021, cudarc 0.17 또는 직접 FFI, CUDA C++ (nvcc via `build.rs`, CUDA 13.4), cuBLASLt, CUB; 레퍼런스 쪽 기록은 Python 3 + numpy shim; 텐서 교환은 safetensors.

## Global Constraints

- 스킬 산출물은 `<user project>/native/` (Cargo 워크스페이스, 자체 git 저장소). 레퍼런스는 수정하지 않는다.
- 생성 코드에 PyTorch/JAX/TF·외부 물리 엔진 없음. 허용: cuBLAS/cuBLASLt/cuDNN/CUB/CUTLASS.
- 사용자 질문 0회. 측정은 처음 1회·끝 1회, 수리했을 때만 끝 측정 재실행.
- 기본 수치: bf16 계산 + fp32 누산·마스터 가중치, 시뮬 상태 fp32(명세가 fp64 필요라고 하면 fp64).
- 허용오차(R5): L1 케이스마다 `|native − ref_hi| ≤ k·|ref_lowp − ref_hi| + atol_floor` (k = 2, atol_floor = dtype ULP 4개). `ref_lowp` 가 0 인 정수·정확 연산은 정확 일치. 고정 표(`harness/src/numerics.rs`)는 `ref_lowp` 기록이 없을 때만.
- 문제 크기(n_env, 네트워크 크기, 지평)는 검증 프로필에서 `spec.yaml` 값으로 고정. 더 큰 "속도 프로필"은 따로 두고 L4 로만 판정.
- 생성 코드의 최적화는 이름 붙은 플래그로 끌 수 있다(`FTA_OFF`, 생성된 flag enum).
- 하네스 출력(R8): 기본 출력 ≤ 10줄, 상세는 `.tfa/*.json`. 실패는 `FAIL <layer> <case> buffer=… step=… env=… err=… (limit …)` / `owner: <file>` / `reproduce: <command>` / `hint: <한 줄>` 형식.
- 첫 대상: Windows 11, RTX 5070 Ti sm_120 16 GB. `sm_80;sm_89;sm_90;sm_120`. Linux 는 CI.
- GPU 테스트는 `#[ignore = "gpu"]` + `FTA_GPU_TESTS=1`(GPU 없는 CI 에서만 건너뜀, 이 머신에서는 작업마다 돌린다). 커널마다 Rust CPU 참조 `*_cpu`.
- 커밋: 저장소 기존 identity, 공동작성자 줄 없음. 작업 단위 커밋.
- 스킬·도구 텍스트는 영어, 사용자 보고는 한국어.

## 측정 규칙 (fta-prof 설정값, 합격선 아님)

| 항목 | 값 |
|---|---|
| 측정 예산 `--budget` | 60 s (측정 구간부터) |
| 기록 구간 상한 `--hold-budget` | 120 s |
| steady 정지 | warmup 5, window 20, CV ≤ 2 % |
| steady 미도달 | `stop: budget`, `confidence: low` 로 보고, 다시 재지 않음 |
| deep(끝만) | `--mode deep --top-k 3 --deep-budget 20` |
| 다른 GPU 프로세스 | 기록, `confidence: shared-gpu` |
| step 경계 | GPU: NVTX `fta_step` / CPU 레퍼런스: `--steps-file` |

- 처음 = `tfa baseline` 이 `fta-prof run --steps-file … --hold-until truth/DONE … -- python tfa_record.py -- <entry>` 를 **한 번** 실행. 정답·난수·명세·모듈 경계 텐서가 같은 실행에서 기록된다. 저정밀 기록(`ref_lowp`), 보류 케이스(다른 시드), 발산 지평은 측정 뒤 replay 로 만든다(측정 아님).
- 끝 = `fta-prof run --contract native/contract.yaml --mode deep … -- native/run --fta-final`: 검증 구간(하니스가 넣은 입력 → `verify_out/` → `DONE`) 뒤 측정 구간.

## 역할 (R7)

| 역할 | 누구 | 보는 것 | 하는 일 |
|---|---|---|---|
| 플래너 | 설계 에이전트 1명 | 레퍼런스 + spec + sol + 기록 데이터 | `contract.yaml` 작성(커널·칸 종류·버퍼·순서·플래그), `tfa contract check`, `tfa native new`. 워커의 `tfa spec ask` 질문에 spec 항목 추가로 답함(코드 조각은 안 넘김) |
| 워커 | 모듈 에이전트(칸이 있는 모듈마다 1명) | 자기 worktree(`native/` 만), spec, 보이는 L1 케이스, 칸 메뉴, 예제 | 자기 칸 채우기. Stop 훅이 빌드 + 자기 L1 을 확인 |
| 저지 | 하네스 | 전부 | `tfa verify`(status.json), 끝 측정, `tfa card audit` → 다음 주기 수리 항목 |
| 수리 | 새 컨텍스트 에이전트 | 수리 항목 + 해당 칸 + SOL 표 | 그 항목 해결 |

## 웨이브와 레인

| 웨이브 | 레인 | 작업 | 선행 |
|---|---|---|---|
| W0 | 1명 | T0 뼈대·고정 인터페이스(진행 중, 아래 「T0 변경 사항」 반영) | — |
| W1 | A 부품 | A1 바닥 → (A2 장치 부품 ∥ A3 학습 부품) → A4 러너 템플릿 | T0 |
| W1 | B fta-prof | B1 → B2 | T0 |
| W1 | C 기록 | C1 shim → C2 `baseline`·`sol`·`spec ask` | T0 (C2 는 B1) |
| W1 | D 계약·생성 | D1 `contract check` → D2 `native new` | T0 (D2 는 A4) |
| W1 | E 배치·감시 | E1a–E1g 카드 배치(카드별 병렬) → E2 `card coverage`; E3 `card audit` ∥ E4 `native lint` ∥ E5 훅 | T0 (E1 은 A 의 부품 이름·칸 종류 목록만) |
| W1 | F 검증 | F1 적대적 `verify` → F2 `bisect`(플래그·모듈 섞기), F3 `train-eq` 병렬 | T0 |
| W1 | G 보고·스킬 | G1 `report --native` ∥ G2 스킬·브리프 | T0 |
| W1 | I 평가 세트 | I1 평가용 레퍼런스 프로젝트 3개 | T0 |
| W2 | 1명 | H1 `tfa go --flow native` | W1 |
| W3 | 병렬 2명 | H2 `examples/cartpole-native/` 완성 예제 ∥ H3 `tfa eval` 첫 실행 | H1 |

## 파일 소유표

| 소유 | 파일 |
|---|---|
| T0 (동결) | `harness/src/{main,mcp,lib,native_cli}.rs`, `harness/src/{contract_types,spec_types,status_types,audit_types,placement_types}.rs`, `native/Cargo.toml`, `native/fta-core/{Cargo.toml,build.rs,src/lib.rs}`, `harness/tests/fixtures/cartpole_ppo/**`, `hooks/hooks.json`, `skills/training-fast-anything/{interfaces.md,contract.md}`, `ontology/cards/vocab.yaml`(부품 이름·칸 종류 목록) |
| A1 | `native/fta-core/src/{arena,stream,graph,guard,types}.rs`, `kernels/common.cuh`, `tests/foundation.rs` |
| A2 | `native/fta-core/src/{tile,reduce,scan,rng}.rs`, `kernels/{tile.cuh,reduce.cuh,scan.cuh,philox.cuh}`, `tests/device_parts.rs` |
| A3 | `native/fta-core/src/{mlp,gemm,optim,loss}.rs`, `kernels/{fused_mlp.cuh,optim.cu,loss.cu}`, `tests/train_parts.rs` |
| A4 | `native/fta-core/src/{runner,verify_harness,io,replay}.rs`, `native/fta-core/tests/runner.rs` |
| A1–A4 각자 | `native/fta-core/parts/<part>.yaml` (부품 설명·내장 기법 id·벤치 결과) |
| B1→B2 | `tools/fta-prof/**` (`fta-prof-model`·수집기 제외) |
| C1 | `harness/shim/{tfa_record,tfa_replay}.py`, `harness/shim/tests/**` |
| C2 | `harness/src/{baseline,sol,spec_ask}.rs`, `harness/tests/baseline_sol.rs` |
| D1 | `harness/src/contract_check.rs`, `harness/tests/contract.rs` |
| D2 | `harness/src/{native_new,codegen}.rs`, `native/templates/rl_sim/**`, `harness/tests/native_new.rs` |
| E1a–E1g | `ontology/cards/placement/<module>.yaml` (각자 하나: sim, obs, policy, algo, runner, datapath, verify) |
| E2 | `harness/src/card_coverage.rs`(기존 `cards.rs` coverage 에서 호출만 추가), `harness/tests/placement.rs` |
| E3 | `harness/src/card_audit.rs`, `harness/tests/card_audit.rs` |
| E4 | `harness/src/native_lint.rs`, `harness/tests/native_lint.rs` |
| E5 | `harness/src/hook.rs`, `harness/tests/hook.rs` |
| F1→F2 | `harness/src/{verify,bisect}.rs`, `harness/tests/{verify,bisect}.rs` |
| F3 | `harness/src/train_eq.rs`, `harness/tests/train_eq.rs` |
| G1 | `harness/src/native_report.rs`, `harness/tests/native_report.rs` |
| G2 | `skills/training-fast-anything/{SKILL.md,workflow.md,verify.md,spec.md}`, `skills/training-fast-anything/agents/**`, `skills/training-fast-anything/domains/{rl-env,sim}.md`, `commands/tfa.md`, `harness/tests/plugin_manifests.rs` |
| I1 | `evals/projects/**` |
| H1 | `harness/src/agent_native.rs`, `harness/tests/flow_native.rs` |
| H2 | `examples/cartpole-native/**`, `harness/tests/e2e_cartpole.rs` |
| H3 | `harness/src/eval.rs`, `evals/results/**`, `harness/tests/eval.rs` |

`ontology/cards/build_cards.py`, `card_map.yaml`, `<module>.md` 는 어떤 작업도 고치지 않는다(분류는 별도 진행 중). 카드 배치는 별도 파일 `placement/*.yaml` 에 둔다.

---

## W0

### Task T0: 뼈대와 고정 인터페이스 (진행 중)

**목표:** W1 이 서로 기다리지 않고 동시에 시작할 수 있게 공용 파일과 인터페이스를 동결한다.

**T0 변경 사항 (이전 판 대비, 진행 중인 T0 에이전트가 반영):**
1. **카드 체크리스트 제거.** `tfa card init`, `tfa card check`, MCP `tfa_card_init`·`tfa_card_check` 와 `card_types.rs` 의 `Record`/`Entry`/`Status`/`Problem`/`ModuleCheck`/`CardCheck`, `paths::CARDS`·`CARD_CHECK`, `ontology/cards/conditions.yaml` 계획을 뺀다. `tfa facts`·`facts_types.rs` 는 `sol`·`native new` 가 장치 정보를 쓰면 남기고, 카드 조건용 키는 뺀다.
2. **audit 타입 변경** (`audit_types.rs` 로 분리 권장): `AuditItem { module, kernel: Option<String>, finding, severity, techniques: Vec<String> /*수리 메뉴*/, sol: Option<{bw_pct, flops_pct, bound}>, evidence }`. `AuditKind::FindingVsNa/FindingVsMissing` 삭제. `Audit { verdict, items, sol_table }` 는 유지.
3. **lint 규칙 축소:** `LintHit.rule` 은 `spawns-python`, `links-framework`, `reads-reference`, `reads-truth` 만. `stub-marker`·`scope-marker` 삭제(R5 센티넬이 대신함).
4. **계약서 `Kernel` 에 필드 추가:** `slot: String` (칸 종류, `ontology/cards/vocab.yaml` 의 `slot_kinds` 중 하나, 예 `integrator`, `contact`, `elementwise`, `reduction`, `mlp`, `scan`, `optimizer`, `loss`, `reset`, `observe`, `io`) — `deny_unknown_fields` 이므로 타입에 넣어야 한다. 선택 필드 `parts: Vec<String>` (쓸 부품 이름).
5. **`ModuleDecl`:** 칸 없는 모듈은 워커를 띄우지 않으므로 `slots: Vec<String>`(커널 이름)을 생성기가 채울 수 있게 선택 필드로.
6. **verify 인자 추가:** `--module <m>`, `--fast`(에이전트마다 결정적으로 다른 표본), `--case <name>[#env]`, `--heldout <dir>`(기본 `paths::HELDOUT`), `--status <path>`(기본 `paths::STATUS`). 네이티브 바이너리는 정답을 읽지 않는다: 하니스가 입력만 `verify_in/` 에 쓰고(`FTA_VERIFY_IN`), 바이너리는 `verify_out/` 에 쓰고, 비교는 `tfa verify` 프로세스가 한다. `FTA_TRUTH_DIR` 환경변수는 쓰지 않는다.
7. **baseline 인자 추가:** `--heldout-seeds 2`, `--lowp f32|bf16`(기본: 레퍼런스 dtype 한 단계 아래). 산출 경로 `truth/` (ref_hi), `truth_lowp/`, `heldout/`, 모듈 경계 텐서는 `truth/seed0.safetensors#<step_fn>/{in,out}/<name>@<step>` 그대로.
8. **bisect 인자 추가:** `--modules all|<list>` — 모듈 단위로 "기록 재생 vs 네이티브"를 섞어 실패 모듈을 좁힘(바이너리 env `FTA_REPLAY_MODULES=<m,…>`).
9. **새 서브커맨드:** `tfa spec ask "<질문>" --module <m>`(→ `paths::QUESTIONS`), `tfa card coverage --placement`(기존 coverage 확장), `tfa hook pre-tool-use|stop`(stdin JSON), `tfa eval run|report`. MCP: `tfa_spec_ask`, `tfa_eval`.
10. **`status_types.rs`:** `native/status.json` = `{ modules: { <m>: { cases: [{name, layer, pass: bool, last_fail: Option<String>}] } }, written_by: "tfa verify", at }`. `tfa verify` 만 쓴다.
11. **`placement_types.rs`:** `ontology/cards/placement/<module>.yaml` = `[{id, place: part:<p> | generator:<feature> | slot:<kind> | repair:<fta-prof rule> | v2 | none, note?}]`.
12. **`ontology/cards/vocab.yaml`:** 부품 이름(`arena stream graph guard tile reduce scan philox injected_rng fused_mlp gemm_lt fused_adamw muon ppo_loss gae smem_pages runner verify_harness replay async_io`), 생성기 기능(`soa_buffers single_graph arena_once stream_plan flag_enum nvtx_steps sentinel_prefill`), 칸 종류(위 4번).
13. **`hooks/hooks.json`:** PreToolUse(Edit|Write|MultiEdit|NotebookEdit|Read|Grep|Glob|Bash) → `tfa hook pre-tool-use`, Stop/SubagentStop → `tfa hook stop`.
14. **픽스처:** `cartpole_ppo/contract.yaml` 의 각 커널에 `slot` 을 단다. 완성 예제 경로는 `examples/cartpole-native/`(H2).
15. `interfaces.md` 에 위 전부 + 네이티브 바이너리 약속(`--fta-final`, `--fta-verify`, `FTA_VERIFY_IN`, `FTA_OFF`, `FTA_REPLAY_MODULES`, `verify_out/*.safetensors`, `verify_out/DONE`, NVTX `fta_step`) + R8 출력 형식 + 역할별 환경변수(`FTA_ROLE=planner|worker|repair`, `FTA_MODULE`, `FTA_REFERENCE_ROOT`).

**완료 정의:** harness·native·tools 세 워크스페이스 빌드, 기존 테스트 통과, `new_subcommands_registered`, `contract_fixture_roundtrip`, `fta_prof_reads_fixture_contract`, `status_and_placement_roundtrip`, `hooks_json_points_to_tfa_hook` 통과. `interfaces.md` 만 읽고 W1 을 시작할 수 있다.
- [ ] 반영 → `cargo test`(harness), `cargo check`(native), `cargo test -p fta-prof`(tools) → Commit `chore(native): scaffold and frozen interfaces`

---

## W1 (병렬)

### Lane A — `native/fta-core` 부품 어휘 (R3)

공통 완료 정의: 부품마다 CPU 참조 `*_cpu` 대비 패리티 테스트, GPU 패리티(`FTA_GPU_TESTS=1`), 마이크로벤치(같은 장치 피크 대비 %), `parts/<part>.yaml`(`{name, api, embeds: [technique ids], bench: {…}}`). 부품은 조립용으로 작게, 내부에 기법을 박아 둔다(예: 타일 로드 = 128비트 coalesced·스위즐·뱅크 충돌 회피, 리덕션 = 워프 셔플 + 결정적 모드).

#### Task A1: 바닥 — arena, stream/event, graph, guard
**인터페이스:** `Ctx::new(device)`(GPU 없으면 CPU 모드), `Ctx::stream`, `Stream::{record, wait}`; `Arena::{new, alloc<T>, freeze, layout}`; `Graph::{capture, launch}`; `guard::step_scope()`(디버그 빌드: 범위 안 동기화·D2H·할당 → 위치와 함께 panic); `fta_core_build::compile_cuda(files, archs)`.
**완료 정의:** `arena_offsets_aligned_and_named`, `arena_alloc_after_freeze_errors`, `guard_panics_on_sync_in_step`, `graph_replays_kernel`(gpu).
- [ ] 테스트 → 구현 → 통과 → Commit `feat(native): fta-core foundation`

#### Task A2: 장치 부품 — tile, reduce, scan, philox (A1 뒤, A3 와 병렬)
**인터페이스:** CUDA 헤더 함수(`tile_load<T,N>`, `tile_store`, `warp_reduce`, `block_reduce<det>`, `scan_discounted`(GAE 역방향 선형 점화식), `philox4x32`)와 Rust 런치 래퍼; `InjectedRng`(기록 난수 주입, Philox 와 같은 호출면).
**완료 정의:** `philox_kat`(Random123), `gae_scan_matches_cpu`, `deterministic_reduce_bitwise_repeatable`, `tile_roundtrip_any_alignment`, 벤치 기록.
- [ ] 테스트 → 구현 → 통과 → Commit `feat(native): device parts tile/reduce/scan/philox`

#### Task A3: 학습 부품 — fused MLP, gemm_lt, fused AdamW/Muon, PPO 손실 (A1 뒤)
**인터페이스:** `FusedMlp::{new, forward, backward}`(작은 MLP 는 전 층 한 커널), `gemm_lt(…, epilogue)`, `FusedAdamW::step`(전역 노름 클립 포함 1커널, lr 장치 스칼라), `Muon::step`, `ppo_loss(…)`.
**완료 정의:** `fused_mlp_matches_cpu`, `adamw_matches_cpu_formula`, `ppo_loss_matches_cpu`, 벤치 기록.
- [ ] 테스트 → 구현 → 통과 → Commit `feat(native): train parts mlp/optim/loss`

#### Task A4: 러너 템플릿 — 생성 골격의 고정 부분 (A2·A3 뒤) (R2, R5, R7)
**목표:** 빠른 구조와 적대적 검증 장치를 생성 코드가 아니라 검증된 부품으로 둔다. 워커는 이 파일을 고칠 수 없다(훅).
**인터페이스:**
- `Runner<S: Slots>`: 아레나 1회 할당, 계약서 순서대로 칸 커널을 부르는 스텝 전체를 그래프 하나로 캡처·재생, 스트림·이벤트 계획 적용, NVTX `fta_step`, `--fta-final`(검증 구간 → 측정 구간), `--fta-verify`. `trait Slots` 는 생성 코드(`contract_gen.rs`)가 구현.
- `VerifyHarness`: L1 케이스 실행 전 출력 버퍼를 NaN/센티넬로 채움(R5-2), `verify_in/` 에서 입력만 읽음, 배치 독립성 실행(환경 하나만 흔든 입력 쌍)(R5-3), `verify_out/` 기록.
- `Replay`: `FTA_REPLAY_MODULES` 에 든 모듈의 칸은 기록된 경계 텐서를 재생(R7 오라클 섞기).
- `AsyncLog`, `AsyncCkpt`(핀 메모리 + 백그라운드 스레드, safetensors).
**완료 정의:** `runner_captures_single_graph`(스텝당 그래프 launch 1회, 호스트 동기화 0), `sentinel_left_untouched_fails`(본문 없는 칸 → 검증 실패), `batch_independence_detects_cross_env_write`, `replay_module_substitutes_boundary_tensors`, `verify_mode_never_opens_truth`(파일 접근 기록).
- [ ] 테스트 → 구현 → 통과 → Commit `feat(native): runner template with sentinel verify harness and module replay`

### Lane B — `tools/fta-prof` (B1 → B2)

#### Task B1: 처음 측정용 — `--steps-file`, `--hold-until`/`--hold-budget`, `--env-per-step`, summary 의 `steps.per_s`·`env_per_s`·`measurement.{stop,confidence,hold_s}`·`gpu_other_processes`
**완료 정의:** `steps_file_drives_steady_stop`, `hold_until_prevents_early_kill`, `budget_without_steady_marks_low_confidence`, `summary_under_8kb_with_new_fields`.
- [ ] 테스트 → 구현 → 통과 → Commit `feat(fta-prof): steps-file, hold-until, env-steps/s, confidence`

#### Task B2: 끝 측정용 — 모듈 귀속, 커널별 SOL 표
**내용:** contract 커널의 `module`·`slot`·`bound` 로 finding evidence 에 `module=`/`slot=` 부착, `summary.json` 의 `sol_table: [{kernel, module, slot, bound, bw_pct, flops_pct, time_pct, launched}]`. `techniques.rs` 의 rule → 기법 id 지도는 유지(수리 메뉴의 원천).
**완료 정의:** `findings_carry_module_and_slot`, `sol_table_lists_every_contract_kernel`, 기존 `all_technique_ids_exist_in_card_map`.
- [ ] 테스트 → 구현 → 통과 → Commit `feat(fta-prof): module attribution and per-kernel SOL table`

### Lane C — 기록 (R1, R5)

#### Task C1: shim — 한 실행에서 명세·정답·난수·경계 텐서, 측정 뒤 replay 로 저정밀·보류 케이스
**인터페이스:**
- `tfa_record.py --out .tfa/baseline --k 64 -- <entry>`: 기록 구간에서 `spec.yaml`(state, `rng_sites`, `step_fns`, 하이퍼파라미터, `algo_guess`, `problem_size: {n_env, hidden, horizon, …}`), `truth/seed0.safetensors`(스텝 함수 경계 in/out 텐서 포함), `rng/seed0.safetensors` → `truth/DONE`, 훅 해제, 이후 `measure` step 표시.
- `tfa_replay.py`: (a) 기록 난수 주입 재실행 확인, (b) `--lowp <dtype>` 로 같은 입력을 저정밀 재실행 → `truth_lowp/`, (c) `--seed <s>` 보류 케이스 → `heldout/`, (d) `--perturb-ulp 1` → 발산 지평, (e) 입력 민감도: 입력을 흔들어도 출력이 거의 안 바뀌는 케이스는 표시해 L1 후보에서 뺌.
**완료 정의:** `spec_has_cartpole_state_and_problem_size`, `boundary_tensors_recorded_per_step_fn`, `truth_done_before_measure_steps`, `replay_with_recorded_rng_is_identical`, `lowp_differs_but_close`, `heldout_uses_other_seed`, `insensitive_case_flagged`.
- [ ] 테스트 → 구현 → 통과 → Commit `feat(shim): one-run recording and post-measure replay (lowp, heldout, horizon)`

#### Task C2: `tfa baseline`, `tfa sol`, `tfa spec ask` (C1·B1 뒤)
**인터페이스:** `tfa baseline --entry "<cmd>"` → fta-prof **한 번** + replay 들 → `.tfa/baseline/{prof, spec.yaml, truth, truth_lowp, heldout, rng, speed.json, horizon.json}`. `tfa sol` → `.tfa/sol.json`. `tfa spec ask "<질문>" --module <m>` → `questions.jsonl` 에 추가하고 "플래너가 spec.yaml 에 답을 추가하면 알림" 한 줄 출력(H1 이 플래너에게 전달).
**완료 정의:** `baseline_spawns_reference_once`, `baseline_outputs_complete`, `sol_cartpole_bytes_bound`, `spec_ask_appends_question`, 출력 ≤ 10줄.
- [ ] 테스트 → 구현 → 통과 → Commit `feat(tfa): one-shot baseline, SOL bound, spec questions`

### Lane D — 계약과 생성기 (R2, R4)

#### Task D1: `tfa contract check`
**검사:** 버퍼 소유 1개, 읽기 전 쓰기·persistent, 스트림 건너는 읽기에 event, 플래그 기법 id 존재, 모듈 파일 겹침 없음, 모든 커널에 `vocab.yaml` 의 `slot`, `parts` 가 어휘에 있음, **검증 프로필의 `dims` 가 `spec.yaml` `problem_size` 와 같음**(R5-1).
**완료 정의:** `rejects_two_owners`, `rejects_missing_event`, `rejects_unknown_technique`, `rejects_overlapping_module_files`, `rejects_unknown_slot`, `rejects_problem_size_mismatch`, `accepts_cartpole_fixture`; 실패 출력이 R8 형식.
- [ ] 테스트 → 구현 → 통과 → Commit `feat(tfa): contract checker`

#### Task D2: `tfa native new` — 빠른 구조가 박힌 골격 생성 (D1·A4 뒤)
**생성물 (`native/`, 자체 git 저장소):**
- `fta-core/` 소스 복사(vendored), `Cargo.toml` 워크스페이스.
- `contract_gen.rs`(버퍼 구조체·오프셋 상수·flag enum·`Slots` 구현으로 러너에 연결), `contract_gen.cuh`(포인터·크기·레이아웃 상수, 커널 시그니처), 런치 래퍼 — 계약 변경은 재생성으로만.
- 커널 칸마다 `native/<module>/kernels/<kernel>.cu`: `__global__` 시그니처(`_in`/`_out` 접미사, 계약서 순서), 빈 본문, 파일 머리에 그 칸 종류의 **메뉴**(`placement` 에서 `slot:<kind>` 인 기법 id 와 한 줄 설명)와 쓸 수 있는 부품 목록.
- 칸마다 L1 테스트(`native/<module>/tests/<kernel>.rs`, R5 센티넬·배치 독립성 포함).
- `native/status.json`(모든 케이스 `pass: false`), `native/run`, 모듈별 README(칸 목록, 경계 텐서, 예제의 같은 칸 경로).
- 모듈별 worktree 준비 명령 `tfa native new --worktrees` → `.tfa/wt/<module>`(native 저장소만, 레퍼런스 없음).
**완료 정의:** `skeleton_builds`, `wrong_dtype_fails_to_compile`, `empty_slot_fails_its_l1_with_sentinel`, `slot_file_has_menu_and_parts`, `status_starts_all_false`, `worktree_has_no_reference`, `vendored_core_identical`.
- [ ] 테스트 → 구현 → 통과 → Commit `feat(tfa): native skeleton generator with fast structure built in`

### Lane E — 기법 배치와 최소 감시 (R3, R6, R9)

#### Task E1a–E1g: 카드 배치 (카드별 1명, 7명 병렬)
**목표:** "모든 기법 적용"을 실행마다 에이전트가 체크하는 대신, 플러그인을 만들 때 한 번 각 기법이 어디서 적용되는지 정해 둔다.
**내용:** `ontology/cards/<module>.md` 의 모든 id 를 `placement/<module>.yaml` 에 하나씩 배치: `part:<p>`(부품에 내장 — 해당 부품 작업의 `parts/<p>.yaml` `embeds` 와 일치해야 함), `generator:<feature>`(골격이 박음), `slot:<kind>`(칸 메뉴), `repair:<rule>`(끝 측정 finding 이 가리킬 때 수리 메뉴), `v2`, `none`(이유). 판단은 작업자에게 맡긴다.
**완료 정의:** 자기 카드의 모든 id 배치, 어휘 밖 값 없음.
- [ ] 작성 → `tfa card coverage --placement`(E2 전이면 `placement_types` 로드 테스트) → Commit `feat(cards): placement of <module> techniques`

#### Task E2: `tfa card coverage --placement` (E1 과 병렬로 작성, E1 완료 뒤 통과)
**검사:** v1 카드의 모든 id 가 어느 placement 에 있음, `part:` 는 `vocab.yaml` 부품이고 그 부품 yaml `embeds` 에 있음(A 완료 뒤), `slot:` 은 어휘 칸 종류, `repair:` 는 fta-prof rule id.
**완료 정의:** `every_v1_id_placed`, `part_placement_matches_embeds`, `unknown_slot_rejected`.
- [ ] 테스트 → 구현 → 통과 → Commit `feat(tfa): placement coverage check`

#### Task E3: `tfa card audit` — 끝 측정 → 수리 항목 (R6)
**내용:** fta-prof findings(severity ≥ 0.02) 마다 `module`·`kernel`·`slot`, 기법 메뉴(fta-prof 매핑 ∩ 그 칸 종류의 `slot:`/`repair:` 배치)와 SOL 값을 붙여 모듈별 수리 항목으로. `sol_table` 은 그대로 첨부. 출력 ≤ 10줄 + `.tfa/audit.json`.
**완료 정의:** `finding_becomes_item_for_owner_module`, `menu_restricted_to_slot_kind`, `tiny_findings_ignored`, `clean_when_no_findings`.
- [ ] 테스트 → 구현 → 통과 → Commit `feat(tfa): audit final profile into repair items`

#### Task E4: `tfa native lint` — 의존성만
**내용:** `native/` 에서 파이썬 프로세스 실행, 프레임워크·외부 엔진 링크/임포트(`build.rs`·`Cargo.toml` 포함), 레퍼런스 경로 읽기, 정답 디렉터리 읽기. 금지어 검사는 없음(R5 센티넬이 대신).
**완료 정의:** `flags_python_spawn`, `flags_torch_link_in_build_rs`, `flags_reference_path`, `flags_truth_read`, `clean_on_fixture`.
- [ ] 테스트 → 구현 → 통과 → Commit `feat(tfa): native dependency lint`

#### Task E5: 훅 `tfa hook pre-tool-use|stop` (R9, R11)
**내용:**
- `pre-tool-use`: stdin 의 도구 호출을 보고, 편집 도구가 `FTA_REFERENCE_ROOT`, `.tfa/baseline/**`, `native/status.json`, `native/fta-core/**`, 생성 파일(`contract_gen.*`, 런치 래퍼), 허용오차 설정을 건드리면 exit 2 + 한 줄 이유("계약서를 고치고 `tfa native new` 를 다시 돌려라" 등). `FTA_ROLE=worker|repair` 면 레퍼런스 경로·`heldout/` 읽기도 막음. Bash 는 리다이렉션·`rm`·`mv`·`cp` 대상 경로가 위 목록이면 막음.
- `stop`: `FTA_ROLE=worker|repair` 일 때 `cargo build` + `tfa verify --module $FTA_MODULE --fast` 실패면 `{"decision":"block","reason":"<R8 형식 실패 3줄>"}` 로 계속 일하게 함. 다른 역할은 통과.
**완료 정의:** `blocks_reference_edit`, `blocks_status_edit`, `blocks_worker_reading_reference`, `allows_slot_edit`, `stop_blocks_on_failing_l1`, `stop_passes_when_l1_green`, `planner_not_blocked_reading_reference`.
- [ ] 테스트 → 구현 → 통과 → Commit `feat(tfa): plugin hooks for hard invariants`

### Lane F — 검증 (R5, R7, R11)

#### Task F1: 적대적 `tfa verify` → F2 `tfa bisect`
**F1 내용:**
- L1: 칸·모듈별 케이스. 하니스(별도 프로세스)가 입력만 `verify_in/` 에 쓰고 네이티브를 `--fta-verify` 로 실행, `verify_out/` 을 `truth/`·`truth_lowp/` 와 상대 허용오차로 비교. 보이는 케이스 + `heldout/` 케이스(워커는 못 읽음). 센티넬이 남은 출력, 배치 독립성 위반은 별도 원인으로 보고.
- L2: 지평 H 까지 정확, 이후 분포. L3: 보상·에피소드 길이·불변량 KS(p ≥ 0.01).
- `--module`, `--case`, `--fast`(에이전트별 결정적 표본) 지원. 결과를 `native/status.json` 에 쓴다(유일한 작성자). 실패 출력은 R8 형식(owner 파일, reproduce 명령, hint: "env 17 만 다름 → env 인덱싱", "센티넬 남음 → 이 출력 안 씀", "heldout 만 실패 → 입력에 따라 달라지지 않음" 등).
**F2 내용:** `tfa bisect --flags all` (`FTA_OFF` 이분 탐색), `--modules all`(모듈 단위 기록 재생 섞기로 실패 모듈 격리). 결과: 최소 실패 집합 + "검증 통과 가장 빠른 판".
**완료 정의:** `l1_relative_tolerance_passes_fused_error`, `l1_fails_beyond_k_times_lowp`, `sentinel_reported_as_unwritten`, `heldout_only_failure_hint`, `batch_independence_hint`, `status_written_only_here`, `l2_horizon_switches_to_distribution`, `l3_detects_reward_shift`, `output_at_most_10_lines`, `bisect_finds_single_bad_flag`, `bisect_isolates_bad_module_by_replay`.
- [ ] 테스트 → 구현 → 통과 → Commit `feat(tfa): adversarial verify and flag/module bisect`

#### Task F3: `tfa train-eq` (L4, 백그라운드)
**내용:** 같은 샘플 수 비열등 판정 + 같은 벽시계 비교, 레퍼런스 로그 CSV/JSONL/TensorBoard, 레퍼런스 실행은 끝 측정 뒤 낮은 우선순위. 실패 시 numerics/algorithm 플래그로 제한한 bisect.
**완료 정의:** `noninferior_pass_when_within_delta`, `noninferior_fail_when_worse`, `reference_logs_csv_parsed`, `waits_for_final_profile`.
- [ ] 테스트 → 구현 → 통과 → Commit `feat(tfa): training-outcome equivalence (L4)`

### Lane G — 보고와 스킬

#### Task G1: `tfa report --native`
**내용:** `.tfa/REPORT.md`(한국어) + `report.json`: 처음·끝 env-steps/s 와 배수, `fta-prof diff`, `sol.json` 대비 %, 커널별 SOL 표(칸 종류·쓴 부품), 측정 신뢰도, `status.json` 요약(L1–L3), L4 상태, audit 항목과 처리 결과, 꺼진 플래그, 빌드·실행법. 느려졌으면 그대로 쓴다.
**완료 정의:** `report_contains_speedup_and_sol`, `report_marks_unverified_from_status`, `report_shows_low_confidence`, `report_states_slowdown_plainly`.
- [ ] 테스트 → 구현 → 통과 → Commit `feat(tfa): native rebuild report`

#### Task G2: 스킬 — 지도 + 완료 정의 + 예제, 역할별 브리프 (R10)
**내용:** `SKILL.md`·`workflow.md` 는 이번 개정에서 지도 형태로 이미 다시 썼다. G2 는 W1 확정 명령에 맞춰 다듬고:
- `agents/planner.md`(목표: 레퍼런스의 계산을 빠른 계약서로; 맥락: spec·sol·기록·`vocab.yaml`·`placement`·예제 contract; 완료: `tfa contract check` 통과 + `tfa native new` 성공. 워커 질문에는 spec 항목으로 답함).
- `agents/worker.md`(목표: 너의 칸을 채워 L1 을 통과; 맥락: worktree, spec, 칸 파일 머리의 메뉴·부품, `examples/cartpole-native` 의 같은 칸; 완료: Stop 훅이 확인 — 빌드 + 자기 L1. 명세가 모자라면 `tfa spec ask`).
- `agents/repair.md`(목표: 수리 항목 하나 해결; 맥락: 항목·칸·SOL 표·fta-prof 요약; 완료: 자기 L1 통과 + 해당 finding 원인 제거).
- `spec.md`(명세 형식), `verify.md`(L1–L4, 상대 허용오차, 보류 케이스).
- `domains/rl-env.md`, `domains/sim.md` → 그 도메인의 계약서 예시와 흔한 함정 몇 줄로 줄임.
**완료 정의:** `plugin_manifests.rs` 확장 `skill_is_map_with_done_definition_and_example`(SKILL.md ≤ 120줄, `examples/cartpole-native` 참조, 완료 정의 절 존재), `skill_references_only_existing_tools`, `briefs_have_goal_context_done`.
- [ ] 테스트 → 작성 → 통과 → Commit `feat(skill): map-style skill and role briefs`

### Lane I — 평가 세트 (R12)

#### Task I1: 평가용 레퍼런스 프로젝트
**내용:** `evals/projects/` 에 v1 레퍼런스 3개: `cartpole_ppo`(픽스처 복사), `contact2d_ppo`(접촉 있는 작은 2D 강체 과제, numpy), `pendulum_sac`(연속 행동, off-policy). 각자 `run.sh`/`run.ps1`, 기대 학습 곡선 기록.
**완료 정의:** 세 프로젝트가 CPU 에서 돌고 `tfa baseline` 이 성공.
- [ ] 작성 → 확인 → Commit `feat(evals): v1 reference projects`

---

## 런타임 흐름 (SKILL.md 에 지도로, H1 이 코드로)

```
0 doctor
1 baseline       tfa baseline — fta-prof 1회(속도·병목·spec·정답·난수·경계 텐서) + replay(저정밀·보류·지평)
2 sol            tfa sol
3 plan           플래너: contract.yaml(커널·칸 종류·부품·버퍼·순서·플래그) → tfa contract check
4 generate       tfa native new --worktrees  (빠른 구조 + 칸 + 메뉴 + L1 + status.json)
5 fill 병렬      워커(칸 있는 모듈마다 1명, 자기 worktree, FTA_ROLE=worker). Stop 훅 = 빌드 + 자기 L1.
                 명세 질문은 tfa spec ask → 플래너가 spec 에 추가
6 merge+final    worktree 병합(파일 겹침 없음) → cargo build --release → fta-prof 끝 측정 1회
7 judge          tfa verify(관문, status.json) + tfa card audit + tfa native lint
8 repair         verify 실패 → tfa bisect(플래그·모듈) → 수리 에이전트 / audit 항목 → 수리 에이전트(병렬)
                 → 6 다시. 항상 "검증 통과 가장 빠른 판"을 남긴다
9 train-eq       tfa train-eq --background
10 report        tfa report --native
```

---

## W2

### Task H1: `tfa go --flow native`
**목표:** 런타임 흐름 0–10 을 사람 개입 없이.
**내용:** 역할별 `claude -p`(브리프 = `agents/<role>.md` + 입력 경로, 환경변수 `FTA_ROLE`, `FTA_MODULE`, `FTA_REFERENCE_ROOT`) 동시 실행, 워커 cwd = 자기 worktree. `questions.jsonl` 을 플래너에게 넘겨 spec 갱신 후 질문한 워커에 알림. 다음 단계 진행은 `status.json`·`audit.json` 만 보고 정한다(R11). 진행 상태 `.tfa/flow.json`. `--agents stub:<dir>` 은 에이전트 대신 디렉터리 결과물 복사.
**완료 정의(CPU, stub):** `flow_measures_exactly_twice_without_repair`, `flow_progress_from_status_json_only`, `flow_routes_spec_questions_to_planner`, `flow_routes_audit_items_to_owner_module`, `flow_repairs_then_remeasures`, `flow_keeps_fastest_passing_build`, `workers_launched_only_for_modules_with_slots`.
- [ ] 테스트 → 구현 → 통과 → Commit `feat(tfa): native rebuild flow orchestration`

## W3 (병렬 2명)

### Task H2: 완성 예제 `examples/cartpole-native/` (R10)
**목표:** 레퍼런스 → spec → contract → 생성 골격 → 채운 칸 → verify 출력 → 보고서까지 실제로 빌드·통과하는 작은 프로젝트. 워커 브리프가 "이 예제의 같은 칸처럼"이라고 가리키는 대상이자 회귀 픽스처.
- [ ] `tfa go --flow native --project evals/projects/cartpole_ppo --agents claude`(GPU) 결과를 정리해 `examples/cartpole-native/` 에 둔다(`reference/`, `.tfa/` 요약, `native/`, `REPORT.md`).
- [ ] 테스트 `e2e_cartpole_cpu`(stub = 예제, L1·L2 통과, lint 0건, status 전부 pass), `e2e_cartpole_gpu`(`#[ignore="gpu"]`, L1–L3 통과, audit 결과와 처음·끝 속도·SOL 이 보고서에 실측으로 있음), `e2e_cartpole_live`(`FTA_E2E=1`).
- [ ] Commit `feat(examples): working cartpole native rebuild`

### Task H3: `tfa eval` 첫 실행 (R12)
**내용:** `tfa eval run --projects evals/projects --agents claude` → `evals/results/<date>/<project>.json`: verify 통과, 배수, 커널별 SOL %, 구조 유사도(레퍼런스 함수 하나당 커널 하나인지, `spec.step_fns` ↔ contract 커널 대응 비율), 수리 주기 수, 질문 수. `tfa eval report` 는 지난 실행과 비교 표. 스킬·도구 변경 때마다 다시 돌린다. 부품 내장과 칸 메뉴의 경계(어떤 기법을 부품으로 옮길지)는 이 결과로 정한다.
**완료 정의:** `eval_metrics_computed_from_artifacts`, `structure_similarity_flags_one_kernel_per_function`, 첫 실행 결과 커밋.
- [ ] 테스트 → 구현 → 첫 실행 → Commit `feat(tfa): skill eval harness and first results`

**전체 완료 정의:** 카트폴에서 L1–L3 통과(관문), lint 0건, `status.json` 전부 pass, 보고서에 처음·끝 속도·SOL % 실측. 평가 세트 첫 결과 기록. 속도는 결과로 보고할 뿐 합격 조건이 아니다.

---

## Review Focus

1. 레퍼런스 난수 → 기록 주입으로 L1/L2 결정적 비교, 빠진 지점은 verify 가 site 를 지목. (C1, A4, F1)
2. 혼돈 시뮬 → 지평 H 뒤 분포 비교. (C1, F1)
3. 에피소드 끝 시점 → 주입 난수에서 리셋 시점 일치, GAE 정렬. (A2, A4, F1)
4. nvcc·GPU 없는 사용자 머신 → 기록·설계·생성·CPU L1 까지 하고 못 잰 것을 보고. (B1, C2, H1)
5. 모듈 경계 → 생성 타입·헤더로 컴파일 에러, `contract check` 가 버퍼 이름과 양쪽 선언. (D1, D2)
6. 범위 낮추기 → 센티넬·보류 케이스·문제 크기 고정·상대 허용오차(검증기), 레퍼런스 없는 worktree·생성 골격(구조), 훅(편집 금지·Stop), status.json(하네스만 완료 표시). (A4, C1, D2, E5, F1)
7. 기법 누락 → 부품 내장(배치는 E1 에서 한 번), 칸 메뉴, 끝 측정 SOL·finding → 수리. 경계는 평가로 조정. (A, E1–E3, H3)
8. 측정 오염 → 기록 훅은 기록 구간만, 저정밀·보류·지평은 측정 뒤 replay. (B1, C1)
