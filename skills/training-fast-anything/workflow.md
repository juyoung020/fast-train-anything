# tfa workflow and files — native rebuild

The skill redesigns the training run from scratch as a native program (see SKILL.md principles). Commands in flow order:

| step | CLI | MCP |
|---|---|---|
| check tools | `tfa doctor` | tfa_doctor |
| start measurement (once) | `tfa baseline --entry "<cmd>"` (runs `fta-prof` once around the reference) | tfa_baseline |
| hardware bound | `tfa sol` | tfa_sol |
| techniques | `tfa plan`, `tfa explain <id>`, `tfa card <module>` | tfa_plan, tfa_explain |
| contract | `tfa contract check native/contract.yaml` | tfa_contract_check |
| generate | `tfa native new`, `tfa facts`, `tfa card init <module>` | tfa_native_new, tfa_facts, tfa_card_init |
| module done? | `tfa card check <module>`, `tfa native lint` | tfa_card_check, tfa_native_lint |
| end measurement (once) | `fta-prof run --contract native/contract.yaml --mode deep --top-k 3 -- native/run --fta-final` | fta-prof mcp |
| gate | `tfa verify --layers L1,L2,L3` | tfa_verify |
| scope audit | `tfa card audit` | tfa_card_audit |
| repair | `tfa bisect --run native/run --flags all` | tfa_bisect |
| L4 | `tfa train-eq --background` | tfa_train_eq |
| report | `tfa report --native` | tfa_report |
| whole flow | `tfa go --flow native --project <dir>` | — |

## Measurement (fta-prof, start and end)
Budget 60 s per run; stops early at steady state (5 warm-up steps, 20-step window, CV ≤ 2 %); deep counters only for the 3 longest kernels at the end (20 s). If steady state is not reached the run is reported with `confidence: low`, not repeated. Compare runs with `fta-prof diff <start> <end>`.

## Files
- Reference project: untouched.
- `.tfa/baseline/`: `prof/` (fta-prof session, summary), `spec.yaml`, `truth/` (+ `horizon.json`), `rng/`, `speed.json`. `.tfa/sol.json`.
- `native/`: `contract.yaml`, `facts.json`, `fta-core/` (vendored base parts), one crate per module (`sim obs policy algo runner datapath verify`), `run`, `cards/<module>.record.yaml`.
- `.tfa/final/prof/`, `.tfa/verify.json`, `.tfa/audit.json`, `.tfa/train_eq.json`, `.tfa/REPORT.md`.
- Native binary contract: `--fta-final`, `--fta-verify`, `FTA_TRUTH_DIR`, `FTA_RNG_DIR`, `FTA_OFF=<flag>[,…]`, `verify_out/*.safetensors`, NVTX range `fta_step`.

## Single-function equivalence tools
`tfa init / record / diff / gate / bench / enable / shadow` check one function against recorded calls using the JSONL protocol (`{"$tensor": {...}}`, `{"$float": "nan"}`, `{"$error": ...}`) and the Python shim (`tfa_shim.py serve mod:fn`). Files live in `.tfa/units/<u>/` (`cases.jsonl`, `heldout/` — do not read, `gate.json`, `bench.json`).
