# tfa workflow and files — native rebuild

| step | CLI | MCP |
|---|---|---|
| check tools | `tfa doctor` | tfa_doctor |
| start measurement (once) | `tfa baseline --entry "<cmd>"` | tfa_baseline |
| lower bounds (design, ideal) | `tfa sol` | tfa_sol |
| spec question (worker → planner) | `tfa spec ask "<question>" --module <m>` | tfa_spec_ask |
| techniques | `tfa plan`, `tfa explain <id>`, `tfa card <module>`, `tfa card coverage --placement` | tfa_plan, tfa_explain |
| contract | `tfa contract check native/contract.yaml` | tfa_contract_check |
| generate | `tfa native new [--worktrees]` | tfa_native_new |
| module check | `tfa verify --module <m> --fast` | tfa_verify |
| end measurement (once) | `fta-prof run --contract native/contract.yaml --mode deep --top-k 3 -- native/run --fta-final` | fta-prof mcp |
| gate | `tfa verify --layers L1,L2,L3` | tfa_verify |
| repair items | `tfa card audit` | tfa_card_audit |
| dependency check | `tfa native lint` | tfa_native_lint |
| isolate a failure | `tfa bisect --flags all --modules all` | tfa_bisect |
| L4 | `tfa train-eq --background` | tfa_train_eq |
| report (a few lines: start, end, lower bounds, verify) | `tfa report --native` | tfa_report |
| whole flow | `tfa go --flow native --project <dir>` | — |
| skill evaluation | `tfa eval run`, `tfa eval report` | tfa_eval |

## Measurement (fta-prof, start and end)
60 s budget per run; stops early at steady state (5 warm-up steps, 20-step window, CV ≤ 2 %); deep counters only for the 3 longest kernels at the end (20 s). Not reaching steady state is reported as `confidence: low`, not repeated.

## Files
- Reference project: untouched; only the planner reads it.
- `.tfa/baseline/`: `prof/`, `spec.yaml`, `truth/` (incl. module-boundary tensors), `truth_lowp/`, `heldout/` (hidden from workers), `rng/`, `speed.json`, `horizon.json`, `questions.jsonl`. `.tfa/sol.json`.
- `native/` (its own git repo): `contract.yaml`, `contract_gen.rs` / `contract_gen.cuh` (generated), `fta-core/` (vendored parts + runner template), one crate per module with `kernels/<kernel>.cu` slots and `tests/`, `run`, `status.json` (written only by `tfa verify`). Worker worktrees: `.tfa/wt/<module>`.
- `.tfa/final/prof/`, `.tfa/verify.json`, `.tfa/audit.json`, `.tfa/lint.json`, `.tfa/train_eq.json`, `.tfa/flow.json`, `.tfa/REPORT.md`, `.tfa/report.json`.
- Native binary: `--fta-final`, `--fta-verify`, `FTA_VERIFY_IN` (inputs only), `FTA_OFF=<flag>[,…]`, `FTA_REPLAY_MODULES=<m>[,…]`, writes `verify_out/*.safetensors`, NVTX range `fta_step`.

## Single-function equivalence tools
`tfa init / record / diff / gate / bench / enable / shadow` check one function against recorded calls using the JSONL protocol (`{"$tensor": {...}}`, `{"$float": "nan"}`, `{"$error": ...}`) and the Python shim (`tfa_shim.py serve mod:fn`). Files live in `.tfa/units/<u>/` (`cases.jsonl`, `heldout/` — do not read, `gate.json`, `bench.json`).
