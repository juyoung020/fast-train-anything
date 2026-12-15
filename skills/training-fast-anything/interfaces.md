# Native program interfaces — what every agent works against

Buffers, slots, launches, the native binary, failure output and role setup. Contract fields: `contract.md` and `contract-shape.md`.

## 1. Commands (all accept global `--project <dir>`, `--root <plugin>`, `--json`)

| command | writes |
|---|---|
| `tfa baseline --entry "<cmd>"` | `.tfa/baseline/{prof,spec.yaml,truth,truth_lowp,heldout,rng,speed.json,horizon.json}` |
| `tfa sol` | `.tfa/sol.json` (incl. device info) |
| `tfa spec ask "<q>" --module m` | appends `.tfa/baseline/questions.jsonl` |
| `tfa contract check [contract]` | stdout |
| `tfa contract request "<change>" --why ".." --module m [--kernel k]` | appends `- CR-<n> [open]` to SPEC.md `## Change requests` |
| `tfa spec check [--only s]` | stdout; runs `spec/steps/*` |
| `tfa glossary check [contract]` | stdout |
| `tfa native new [--worktrees --force]` | `native/**`, `.tfa/wt/<module>` |
| `tfa card audit` | `.tfa/audit.json` |
| `tfa native lint [--dir native]` | `.tfa/lint.json` |
| `tfa verify [--module m --case c[#env] --fast --heldout --replay m,.. --run bin]` | `.tfa/verify.json`; the one writer of `native/status.json` |
| `tfa bisect [--flags all\|list \| --modules all\|list]` | `.tfa/bisect.json` |
| `tfa train-eq` | `.tfa/train_eq.json` |
| `tfa judge` | `.tfa/judge.json` (with `next:`), appends `.tfa/candidates.jsonl` |
| `tfa report` | `.tfa/REPORT.md`, `.tfa/report.json` |
| `tfa go` | `.tfa/flow.json` |
| `tfa mcp --role planner\|worker\|repair` | stdio MCP server with that role's core tools from `harness/tool_registry.yaml` |

## 2. Naming

- Truth tensors: `<fn>/in/<arg>@<call>`, `<fn>/out/<pos>@<call>` (`<call>` counts that function's calls from 0; dict args `<arg>.<key>`, methods `self.<attr>`).
  Files: `truth/seed0.safetensors` (ref_hi), `truth_lowp/seed0.safetensors`, `heldout/seed<s>.safetensors` (same names).
- RNG sites: `<calling fn>.<method>` (`reset_done.uniform`), `#2`.. for more sites in one function. `rng/seed<s>.safetensors` tensor `<site>@<c>` = draws made during call `c` of the calling function (absent = none).
- L1 case keys `<buffer>` / `<buffer>[i]`; values = truth names without file.

## 3. Buffers, slots and launches

- Every buffer lives in one arena allocation at a named, 128-byte-aligned offset; slots reach it through the generated typed accessors in `contract_gen.cuh` / `contract_gen.rs`.
- One slot file per kernel: `native/<module>/kernels/<kernel>.cu`. It opens with its slot kind's technique menu; the body is the worker's.
- The runner launches the contract `order` inside one captured CUDA graph per step; a `repeat` passes its index to the kernels. `setup` kernels run once, eagerly, before the first step.
- fta-core parts (`ontology/cards/vocab.yaml` `parts`, API in `native/fta-core/parts/<part>.yaml`) are the primitives for tiles, reductions, scans, RNG (`philox`, `injected_rng`), MLPs and optimizers.
- Agent builds compile for the device's SM only (`FTA_CUDA_ARCHS`, from `.tfa/sol.json` `device.sm`).

## 4. Native binary (generated launcher: `run.cmd` on Windows, `run` on Linux)

| interface | meaning |
|---|---|
| `--fta-final` | warm-up/verify phase then measured phase; one NVTX range `fta_step` per training step |
| `--fta-verify` | read `$FTA_VERIFY_IN` (default `verify_in/`: `cases.json` + input safetensors), prefill outputs with sentinels (NaN / 0xA5), run each case, write `verify_out/<case>.safetensors`, then `verify_out/DONE`; truth stays outside the binary |
| `--fta-train --seed S --samples N --log-csv F` | plain training run for train-eq |
| `FTA_OFF=a,b` | contract flags turned off |
| `FTA_REPLAY_MODULES=m,..` | slots of these modules replay recorded boundary tensors (oracle mixing) |
| `FTA_DEVICE=cpu\|cuda:N` | device choice; CPU path = parts' `*_cpu` |

Tolerance: `|native − ref_hi| ≤ k·|ref_lowp − ref_hi| + 4 ULP` per element (k = 2). Cases with `~env<e>` perturb one env (batch independence, compared on buffers with an `n_env` axis), `~h<s>` are held-out.

## 5. Failure output

Default stdout ≤ 10 lines, details in `.tfa/*.json`. A failure names the buffer, index, env, owning file and reproduce command:
```
FAIL L1 sim.sim_step  buffer=state  index=0  env=5  first_bad=[5,2]  err=4.1e-3 (limit 6.0e-5)
owner: native/sim/kernels/sim_step.cu   reproduce: tfa verify --case sim_step_t0#5
hint: only env 5 differs -> per-env indexing
```
Hints include "sentinel left -> output never written", "heldout only -> result does not depend on inputs".

## 6. Roles and hooks

Agents get `FTA_ROLE=planner|worker|repair`, `FTA_MODULE=<m>`, `FTA_REFERENCE_ROOT=<dir>`. Workers and repairs run in `.tfa/wt/<module>` (native repo only).
`hooks/hooks.json`: PreToolUse (Edit|Write|MultiEdit|NotebookEdit|Read|Grep|Glob|Bash) → `tfa hook pre-tool-use`; Stop/SubagentStop → `tfa hook stop`. The hooks act only in a project with `.tfa/`.
Stop holds a worker or repair while code under its directory has comments. For a repair it also runs `cargo build` and L1 of its module; after 5 (`FTA_HOOK_MAX_STOPS`) holds on the identical failure it lets the agent stop and writes `.tfa/stuck/<module>.json`. Workers write every slot once; the harness builds and checks L1 after they stop.
