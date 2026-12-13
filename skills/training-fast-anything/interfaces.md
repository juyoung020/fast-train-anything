# Native rebuild — frozen interfaces (T0)

Read this, then your task in `docs/superpowers/plans/2026-12-12-native-rebuild.md`. Edit only the files you own
(plan "파일 소유표"). Need a change to anything in §1? Ask the T0 owner.

## 1. Frozen files

| file | what |
|---|---|
| `harness/src/native_cli.rs` | every native subcommand's flags (`*Args`), `paths::*` defaults, `MODULES`, `Env` (`project`, `root`, `json`, `path()`, `plugin_root()`), `not_built()` |
| `harness/src/{main,mcp,lib}.rs` | CLI + MCP registration; `lib.rs` exposes every module so tests call `tfa::<mod>` |
| `harness/src/contract_types.rs` | `Contract` (see `contract.md`) |
| `harness/src/spec_types.rs` | `Spec` = `.tfa/baseline/spec.yaml` (example: fixture `spec.yaml`) |
| `harness/src/status_types.rs` | `Status` = `native/status.json` |
| `harness/src/audit_types.rs` | `Audit`, `AuditItem`, `Lint`, `LintHit`, `LINT_RULES` |
| `harness/src/placement_types.rs` | `Placement`, `Place`, `Vocab` |
| `harness/src/result_types.rs` | `load`/`save` + speed, sol, horizon, staged cases, verify, bisect, train-eq results |
| `native/Cargo.toml`, `native/fta-core/{Cargo.toml,build.rs,src/lib.rs}`, `native/fta-core-build/**` | workspace, module list, CUDA build |
| `harness/tests/fixtures/cartpole_ppo/**` | `reference.py`, `contract.yaml`, `spec.yaml` |
| `hooks/hooks.json`, `ontology/cards/vocab.yaml`, this file, `contract.md` | |

Lane entry point: `pub fn run(env: &Env, a: &<X>Args) -> Res<Outcome>` in your file (stub returns `not built yet: <cmd>`, exit 2).
`hook::run` returns the exit code instead. `Outcome {verdict, data, text}` (`unit.rs`), `Res<T> = Result<T, String>` (`util.rs`).

## 2. Commands (all accept global `--project <dir>`, `--root <plugin>`, `--json`)

| command | args struct | owner | writes |
|---|---|---|---|
| `tfa baseline --entry "<cmd>" [--k 64 --budget 60 --hold-budget 120 --env-per-step N --heldout-seeds 2 --lowp f32\|bf16\|f16]` | `BaselineArgs` | C2 | `.tfa/baseline/{prof,spec.yaml,truth,truth_lowp,heldout,rng,speed.json,horizon.json}` |
| `tfa sol` | `SolArgs` | C2 | `.tfa/sol.json` (incl. device info) |
| `tfa spec ask "<q>" --module m` | `SpecAskArgs` | C2 | append `.tfa/baseline/questions.jsonl` |
| `tfa contract check [contract]` | `ContractCheckArgs` | D1 | stdout only |
| `tfa contract request "<change>" --why ".." --module m [--kernel k]` | — | — | appends `- CR-<n> [open]` to SPEC.md `## Change requests` |
| `tfa spec check [--only s]` | — | — | stdout; runs `spec/steps/*` |
| `tfa glossary check [contract]` | — | — | stdout |
| `tfa bootstrap` | — | — | SPEC.md, spec/steps/00_contract_check, `.tfa/no_comments.txt` (idempotent) |
| `tfa native new [--worktrees --force]` | `NativeNewArgs` | D2 (+`codegen.rs`) | `native/**`, `.tfa/wt/<module>` |
| `tfa card coverage --placement` | `CardCoverageArgs` | E2 (`card_coverage.rs`; plain `card coverage` stays in `cards.rs`) | stdout |
| `tfa card audit [--prof --min-severity 0.02]` | `CardAuditArgs` | E3 | `.tfa/audit.json` |
| `tfa native lint [--dir native]` | `NativeLintArgs` | E4 | `.tfa/lint.json` |
| `tfa hook pre-tool-use\|stop` | `HookArgs` | E5 | — |
| `tfa verify [--module m --case c[#env] --fast --heldout --stage --replay m,.. --run bin]` | `VerifyArgs` | F1 | `.tfa/verify.json`, **sole writer** of `native/status.json` |
| `tfa bisect [--flags all\|list \| --modules all\|list]` | `BisectArgs` | F2 | `.tfa/bisect.json` |
| `tfa train-eq` | `TrainEqArgs` | F3 | `.tfa/train_eq.json` |
| `tfa report` | `NativeReportArgs` | G1 | `.tfa/REPORT.md`, `.tfa/report.json` |
| `tfa go` | `GoNativeArgs` | H1 | `.tfa/flow.json` |
| `tfa eval run\|report` | `EvalArgs` | H3 | `evals/results/<date>/`, `tool_ledger.json` |
| `tfa judge [--gap --dry-run]` | `JudgeArgs` | — | `.tfa/judge.json` (with `next:`), appends `.tfa/candidates.jsonl` |
| `tfa calib show [--gpu]` | — | — | stdout |
| `tfa mcp [--role planner\|spec]` | — | — | stdio MCP server; core tools of the role from `harness/tool_registry.yaml` |

MCP tools: generated from `harness/tool_registry.yaml` (tier core, per role).

## 3. Naming

- Truth tensors: `<fn>/in/<arg>@<call>`, `<fn>/out/<pos>@<call>` (`<call>` counts that function's calls from 0; dict args `<arg>.<key>`, methods `self.<attr>`).
  Files: `truth/seed0.safetensors` (ref_hi), `truth_lowp/seed0.safetensors`, `heldout/seed<s>.safetensors` (same names).
- RNG sites: `<calling fn>.<method>` (`reset_done.uniform`), `#2`.. for more sites in one function. `rng/seed<s>.safetensors` tensor `<site>@<c>` = draws made during call `c` of the calling function (absent = none).
- L1 case keys `<buffer>` / `<buffer>[i]`; values = truth names without file.

## 4. Native binary contract (generated `native/run`, implemented by fta-core A4)

| interface | meaning |
|---|---|
| `--fta-final` | warm-up/verify phase then measured phase; one NVTX range `fta_step` per training step |
| `--fta-verify` | read `$FTA_VERIFY_IN` (default `verify_in/`: `cases.json` = `StagedCases` + input safetensors), prefill outputs with sentinels (NaN / 0xA5), run each case, write `verify_out/<case>.safetensors`, then `verify_out/DONE` (`VerifyDone`). Never reads truth. |
| `--fta-train --seed S --samples N --log-csv F` | plain training run for train-eq |
| `FTA_OFF=a,b` | contract flags turned off |
| `FTA_REPLAY_MODULES=m,..` | slots of these modules replay recorded boundary tensors (oracle mixing) |
| `FTA_DEVICE=cpu\|cuda:N` | device choice; CPU path = parts' `*_cpu` |

Tolerance (F1): `|native − ref_hi| ≤ k·|ref_lowp − ref_hi| + 4 ULP` per element (k = 2). Cases with `~env<e>` perturb one env (batch independence), `~h<s>` are held-out.

## 5. fta-core parts and slots

Parts, generator features and slot kinds: `ontology/cards/vocab.yaml` (owner task per part). Modules: A1 `arena stream graph guard types`,
A2 `tile reduce scan philox`, A3 `mlp gemm optim loss`, A4 `runner verify_harness replay io`. Each part ships `native/fta-core/parts/<part>.yaml`
`{name, api, embeds: [technique ids], bench}`, a `*_cpu` reference and a parity test (`FTA_GPU_TESTS=1` for GPU).
CUDA build: `fta_core_build::compile_cuda(files, archs)` from `build.rs` (nvcc + MSVC env via vswhere on Windows; archs `sm_80;sm_89;sm_90;sm_120`, override `FTA_CUDA_ARCHS`; `FTA_NO_CUDA=1` = CPU build; `cfg(fta_cuda)` when built with CUDA). Verified: compiles 4 archs and runs on the RTX 5070 Ti.

## 6. Placement (E1/E2)

`ontology/cards/placement/<module>.yaml` = `[{id, place, note?}]`, `place` ∈ `part:<p> | generator:<f> | slot:<kind> | repair:<fta-prof rule> | harness:<tool> | v2 | none`.
`harness:<tool>` (vocab `harness`) = applied by our tooling (fta-prof, tfa verify/baseline/bisect/report/lint/audit), technique-wide.
Cross-card rules (`tfa card coverage --placement`): `v2` may not be applied in v1 by another card; a `harness:` id has one tool and is never `none` elsewhere. Other per-card differences are module-local.
Repair menu (`tfa card audit`) = fta-prof mapping ∪ `repair:<rule>` placements, minus ids no card applies in v1 and slot techniques of other kinds.

## 7. Output format (R8)

Default stdout ≤ 10 lines, details in `.tfa/*.json`. Failures:
```
FAIL L1 sim.sim_step  buffer=state  index=0  env=5  first_bad=[5,2]  err=4.1e-3 (limit 6.0e-5)
owner: native/sim/kernels/sim_step.cu   reproduce: tfa verify --case sim_step_t0#5
hint: only env 5 differs -> per-env indexing
```
Hints include "sentinel left -> output never written", "heldout only -> result does not depend on inputs".

## 8. Roles and hooks

Agents get `FTA_ROLE=planner|worker|repair`, `FTA_MODULE=<m>`, `FTA_REFERENCE_ROOT=<dir>`. Workers run in `.tfa/wt/<module>` (native repo only).
`hooks/hooks.json`: PreToolUse (Edit|Write|MultiEdit|NotebookEdit|Read|Grep|Glob|Bash) → `tfa hook pre-tool-use`; Stop/SubagentStop → `tfa hook stop`.
The hook must be a no-op (exit 0, no output) outside a project with `.tfa/` — the plugin is installed for every session. Stop blocks worker/repair while code under the agent's cwd has comments (no-comments rule); it runs `cargo build` + `tfa verify --layers L1 --fast --module $FTA_MODULE` for repair only (workers are never made to build or test); after 5 (`FTA_HOOK_MAX_STOPS`) consecutive blocks on the identical failure it lets the agent stop and writes `.tfa/stuck/<module>.json` for the repair role (cleared when L1 goes green).

## 9. Decisions made in T0 (where the plan was silent)

- `tfa facts` and the card checklist were removed; device info lives in `sol.json`.
- `ppo_loss_and_grad` in the reference was split into `mlp_forward_train` / `ppo_loss` / `mlp_backward` so each slot has boundary tensors (bit-identical results).
- L1Case got `index` and `rng_calls`; rng draws are keyed by the calling function's call so held-out seeds reuse cases.
- Bisect takes `--flags` or `--modules` (exclusive; default `--flags all`).
- `tfa` runs on a 64 MB thread (debug builds overflowed the main stack on Windows).
- Lint scans `--dir` (default `native`).
