# tfa workflow and files

| step | CLI | MCP |
|---|---|---|
| check tools | `tfa doctor` | tfa_doctor |
| profile | `tfa profile -- python train.py` | tfa_profile |
| plan | `tfa plan [--bottleneck b]` | tfa_plan |
| technique | `tfa explain <id>` / `tfa query --bottleneck b` | tfa_explain / tfa_query |
| unit | `tfa init <u> ...` | tfa_init |
| record | `tfa record <u>` | tfa_record |
| compare | `tfa diff <u>` | tfa_diff |
| done? | `tfa gate <u>` | tfa_gate |
| speed | `tfa bench --unit <u>` / `tfa compare a.json b.json` | tfa_bench / tfa_compare |
| swap in | `tfa enable <u>` / `tfa disable <u>` | tfa_enable / tfa_disable |
| live check | `TFA_MODE=shadow` run, then `tfa shadow <u>` | tfa_shadow |
| fuzz | `tfa fuzz <u> --seed 3 --keep` | tfa_fuzz |
| CI | `tfa check` (GitHub Action `action.yml`) | tfa_check |
| report | `tfa report` | tfa_report |
| state | `tfa status`, `tfa map --check`, `tfa log` | tfa_status, tfa_map, tfa_log |

## JSONL protocol
The original and candidate commands read one JSON input per stdin line and print one JSON output per line.
Tensors: `{"$tensor": {"dtype": "f32", "shape": [n], "b64": "..."}}`; special floats `{"$float": "nan"}`; exceptions `{"$error": "ValueError", "message": "..."}`.
The Python shim (`.tfa/units/<u>/tfa_shim.py serve mod:fn`) does this for any Python function taking numpy/torch/plain values.

## Files (`.tfa/units/<u>/`)
`unit.json` (config, tolerance, bench, budget, enable), `inputs.jsonl` (real sampled inputs), `cases.jsonl` (visible), `heldout/cases.jsonl` (hidden — do not read), `fingerprint.json`, `known-failures.txt` / `known-diffs.jsonl` (ratchets, user decisions), `trend.jsonl`, `last_diff.json`, `gate.json`, `bench.json`, `enable.json`, `shadow.jsonl`, `TASK.md`. Project level: `.tfa/RULES.md`, `.tfa/audit.jsonl`, `.tfa/MAP.md`, `.tfa/REPORT.md`, `.tfa/results/` (MCP pages).
