# Native rebuild — harness build notes

Notes for FTA harness developers: frozen files, command owners, placement rules and decisions made while building FTA. Build plan: `docs/superpowers/plans/2026-12-12-native-rebuild.md` (file ownership table "파일 소유표"); changes to a frozen file go through the T0 owner. Agent-facing interfaces: `skills/training-fast-anything/interfaces.md`.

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
| `hooks/hooks.json`, `ontology/cards/vocab.yaml`, `skills/training-fast-anything/{interfaces,contract}.md`, this file | |

Lane entry point: `pub fn run(env: &Env, a: &<X>Args) -> Res<Outcome>` in your file (stub returns `not built yet: <cmd>`, exit 2).
`hook::run` returns the exit code instead. `Outcome {verdict, data, text}` (`unit.rs`), `Res<T> = Result<T, String>` (`util.rs`).

## 2. Command owners

| command | args struct | owner |
|---|---|---|
| `tfa baseline --entry "<cmd>" [--k 64 --budget 60 --hold-budget 120 --env-per-step N --heldout-seeds 2 --lowp f32\|bf16\|f16]` | `BaselineArgs` | C2 |
| `tfa sol` | `SolArgs` | C2 |
| `tfa spec ask "<q>" --module m` | `SpecAskArgs` | C2 |
| `tfa contract check [contract]` | `ContractCheckArgs` | D1 |
| `tfa contract request "<change>" --why ".." --module m [--kernel k]` | — | — |
| `tfa spec check [--only s]` | — | — |
| `tfa glossary check [contract]` | — | — |
| `tfa bootstrap` | — | — |
| `tfa native new [--worktrees --force]` | `NativeNewArgs` | D2 (+`codegen.rs`) |
| `tfa card coverage --placement` | `CardCoverageArgs` | E2 (`card_coverage.rs`; plain `card coverage` stays in `cards.rs`) |
| `tfa card audit [--prof --min-severity 0.02]` | `CardAuditArgs` | E3 |
| `tfa native lint [--dir native]` | `NativeLintArgs` | E4 |
| `tfa hook pre-tool-use\|stop` | `HookArgs` | E5 |
| `tfa verify [--module m --case c[#env] --fast --heldout --stage --replay m,.. --run bin]` | `VerifyArgs` | F1 |
| `tfa bisect [--flags all\|list \| --modules all\|list]` | `BisectArgs` | F2 |
| `tfa train-eq` | `TrainEqArgs` | F3 |
| `tfa report` | `NativeReportArgs` | G1 |
| `tfa go` | `GoNativeArgs` | H1 |
| `tfa eval run\|report` | `EvalArgs` | H3 |
| `tfa judge [--gap --dry-run]` | `JudgeArgs` | — |
| `tfa calib show [--gpu]` | — | — |
| `tfa mcp [--role planner\|spec]` | — | — |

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

## 9. Decisions made in T0 (where the plan was silent)

- `tfa facts` and the card checklist were removed; device info lives in `sol.json`.
- `ppo_loss_and_grad` in the reference was split into `mlp_forward_train` / `ppo_loss` / `mlp_backward` so each slot has boundary tensors (bit-identical results).
- L1Case got `index` and `rng_calls`; rng draws are keyed by the calling function's call so held-out seeds reuse cases.
- Bisect takes `--flags` or `--modules` (exclusive; default `--flags all`).
- `tfa` runs on a 64 MB thread (debug builds overflowed the main stack on Windows).
- Lint scans `--dir` (default `native`).

## 10. Kernel phase timing (fta_region.cuh)

`tools/fta-instr/include/fta_region.cuh` times phases inside a kernel with `%globaltimer`. The macros compile to nothing unless `FTA_REGIONS` is defined.

```
#define FTA_REGIONS
#include "fta_region.cuh"
__global__ void k(...) {
    FTA_REGION_SCOPE(8);
    FTA_REGION_BEGIN(load); ... FTA_REGION_END(load, 0);
    FTA_REGION_BEGIN(math); ... FTA_REGION_END_AFTER(math, 1, value);
    FTA_REGION_COMMIT();
}
host: fta_region_init(cap, shift); fta_region_name(0, "load"); fta_region_name(1, "math"); ... fta_region_flush(stream);
```

- Thread (0,0,0) of each sampled block (linear block id a multiple of 2^shift) keeps its records `{t0, t1, region, block, smid}` in shared memory (`FTA_REGION_SCOPE(n)`, at most n per block) and `FTA_REGION_COMMIT()` writes them to the device buffer with one atomicAdd per block.
- `FTA_REGION_END_AFTER(var, id, value)` reads the end time after the float `value` is computed (register-only phases).
- `fta_region_flush` appends the records to `$FTA_REGION_OUT` (set by `fta-prof run`); without it recording is off. The file also carries GPU-host clock calibrations (tightest of 32 ping-pong rounds through mapped host memory).
- One translation unit per buffer (the device symbols are static). Each TU appends to `$FTA_REGION_OUT` (one write per frame), so several slot files share one file; region ids are unique across the contract (kernel index x 16 + phase index).
- Contract `phases:` drive it: `tfa native new` copies the header to `gen/fta_region.cuh`, wraps each phase of the slot skeleton and emits `fta_region_<kernel>(int flush)` (init with at most 8 sampled blocks per launch and phase names, or flush). The runner calls `Slots::region(false)` before building the runner and `region(true)` after `run_final`.
- The flow's measure job builds with `FTA_NVCC_FLAGS=-DFTA_REGIONS` when any kernel has phases (both launches of the job run that build) and rebuilds without afterwards. Region cost: not measured (the GPU run crashed the system).
- fta-prof turns the records into `regions` (per-phase mean time and share of the kernel); `tfa` gap analysis copies them to `gap.json` `kernels[].phases`.
