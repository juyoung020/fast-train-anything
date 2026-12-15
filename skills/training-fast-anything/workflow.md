# tfa workflow and files — native rebuild

| step | CLI | MCP |
|---|---|---|
| check tools | `tfa doctor` | CLI only |
| start measurement (once) | `tfa baseline --entry "<cmd>"` | CLI only |
| lower bounds (design, ideal) | `tfa sol` | tfa_sol |
| spec question (worker → planner) | `tfa spec ask "<question>" --module <m>` | tfa_spec_ask |
| techniques | `tfa onto search "<query>"`, `tfa explain <id>` | tfa_onto_search, tfa_explain |
| contract | `tfa contract check native/contract.yaml`, `tfa contract request "<change>"` | tfa_contract_check (request: CLI only) |
| spec | `tfa spec check`, `tfa glossary check` | tfa_spec_check, tfa_glossary_check |
| generate | `tfa native new [--worktrees]` | CLI only |
| module check (repair: the exact command in its prompt) | `tfa verify --module <m> --fast` | tfa_verify |
| end measurement (flow, once per round) | `fta-prof run --contract native/contract.yaml --mode deep --top-k 3 -- native/run --fta-final` (`run.cmd` on Windows) | flow |
| gate | `tfa verify --layers L1,L2,L3` | tfa_verify |
| next action (flow) | `tfa judge` | CLI only |
| repair items | `tfa card audit` | flow |
| dependency check | `tfa native lint` | CLI only |
| isolate a failure | `tfa bisect --flags all --modules all` | CLI only |
| L4 | `tfa train-eq` | CLI only |
| report (a few lines: start, end, lower bounds, verify) | `tfa report` | CLI only |
| whole flow | `tfa go --project <dir>` | tfa_go |
| tool usage per tool | `tfa eval report` | — |

## Measurement (fta-prof, start and end)
60 s budget per run; stops early at steady state (5 warm-up steps, 20-step window, CV ≤ 2 %); deep counters only for the 3 longest kernels at the end (20 s). A run that misses steady state is reported once with `confidence: low`.

## Files
- Reference project: frozen; the planner is the one role that reads it.
- `.tfa/baseline/`: `prof/`, `spec.yaml`, `truth/` (incl. module-boundary tensors), `truth_lowp/`, `heldout/` (hidden from workers), `rng/`, `speed.json`, `horizon.json`, `questions.jsonl`. `.tfa/sol.json`.
- `native/` (its own git repo): `contract.yaml`, `contract_gen.rs` / `contract_gen.cuh` (generated), `fta-core/` (vendored parts + runner template), one crate per module with `kernels/<kernel>.cu` slots and `tests/`, `run`, `status.json` (written only by `tfa verify`). Worker worktrees: `.tfa/wt/<module>`.
- `.tfa/final/prof/`, `.tfa/verify.json`, `.tfa/audit.json`, `.tfa/lint.json`, `.tfa/train_eq.json`, `.tfa/flow.json`, `.tfa/REPORT.md`, `.tfa/report.json`.
- Native binary: `--fta-final`, `--fta-verify`, `FTA_VERIFY_IN` (inputs only), `FTA_OFF=<flag>[,…]`, `FTA_REPLAY_MODULES=<m>[,…]`, writes `verify_out/*.safetensors`, NVTX range `fta_step`.

## Tool registry
`harness/tool_registry.yaml` is the one list of tools: `tool`, `tier` (core: listed by `tfa mcp --role planner|worker|repair`, at most 10 per role; flow: run by `tfa go` itself, no role; cli_only: FTA release tools, no role), `roles` (core only), `when_to_use` (starts "Use when", names the cheaper tool to try first), `upstream_trigger`. MCP descriptions come from it. Every MCP call and CLI run in a project with `.tfa/` appends `.tfa/tool_usage.jsonl` `{ts, role, tool, tier, ms, out_bytes, trigger}`; pass `trigger` (MCP) or `TFA_TRIGGER` (CLI) when a call follows a verdict; `tfa eval report` sums calls, time and bytes per tool.
