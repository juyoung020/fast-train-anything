# erkamyaman/rust-anything

Commit `3bccc0f4bd2af69c12e742b23e511aded533cb47` (Cargo.toml 5.3.1, pushed 2026-12-11). MIT. The local crates.io copy 5.1.0 was also compared.

## Overview
A single Rust binary CLI + 31 MCP tools of the same name + a Claude/Codex plugin + skills that move an app to Rust one "unit" at a time, comparing at every step against behavior recorded (`cases.jsonl`) by actually running the original. It covers everything from speeding up a single function (`go`) to turning a whole app into pure Rust (`app record → front-door → wire → lift`) and creating a new CLI from a spec (`new`, `spec check`). TS/JS, Python, C, Go, Ruby, Java, Kotlin, PHP, C#, PowerShell, Swift.

Relevance to training acceleration: **partial**. There are no GPU- or training-specific techniques, but it is a reference implementation of the harness devices (record-and-replay comparison, tolerance policy, held-out, anti-cheating gate, measurement decomposition, ratchet, audit log, agent rule file) that tfa needs to perform "verified optimization".

## Speed claims
| Target | Number | Source | Condition |
|---|---|---|---|
| Fuse.js | 32x (all cores), 5.3x (1 core) | README.md | 50,000 strings, batch class |
| Prettier CLI | 3.63 s → 0.20 s, 18x | README.md | 59 real files, mostly removing Node startup, about 7x per file |
| Maskito | 7.6x per call, 29x batch / some functions 0.52x | README.md | Slowed-down functions are disclosed as they are |

## Techniques
1. **Record-and-replay comparison** (`src/recording.rs`, `src/mismatch.rs`): the original is run on type-based generated inputs (non-ASCII, emoji, -0, NaN, ...), `--inputs`, `--from-tests` (calls made by the original test suite), and class-state exploration (`explore`), recording returns, exceptions, post-call arguments and stdout. Fingerprints (FNV-1a + per-file sha256) detect original changes, case edits and omissions, and the gate rejects them. The diff groups mismatches into "distinct difference" groups and attaches the location of the first difference (JSON path, character) and likely causes (float rounding, -0 vs 0, key order, ...).
2. **Floating-point tolerance policy** (`src/tolerance.rs`): `|e−a| ≤ tol·max(|e|,|a|,1)`. Anything above 1e-6 needs `--allow-large-tolerance`. Integers, strings, and `3` vs `3.0` are always exact. The value is stored in the crate so all later verdicts use the same value, and it is shown in the verdict text `comparison`.
3. **held-out** (`src/gate.rs`): the gate compares unseen cases using fresh inputs from a new seed, a variation of one recorded input, and class re-exploration.
4. **Anti-cheating gate** (`src/gate.rs`, `src/stdlib_copies.rs`): fmt, clippy `-D warnings`, cargo test, `unsafe` only with SAFETY comments, `unimplemented!` forbidden, hardcoding recorded values forbidden (only the `// recorded-literal: <reason>` exception), running the original or other programs and reading recordings forbidden, decreasing tests/asserts relative to the last pass forbidden, unwrap/panic in error-returning functions forbidden, original line count capped at 3x+50, and detection of hand-written standard-library clones. On failure MCP `isError: true` + `verdict: "fail"` + per-item `fix`.
5. **selftest = checker check** (`src/selftest.rs` `PLANTS` 17 kinds): plants no-ops, always-raise, wrong exception type, a table of recorded values, process exit, original shell calls, cases.jsonl include, extra output, and so on, to verify that each check actually rejects them.
6. **bench decomposition** (`src/bench.rs`, `src/harness.rs`): per function, original ns / port (including crossing) / port alone `port_ns` / crossing `crossing_ns`. Repeats for `min_ms` (200). A busy-machine warning from the load average, Node version comparison, `--counts` allocation counts, `--instructions` callgrind. Verdicts: ship / keep the original for slow functions / port acceleration / go to a larger unit.
7. **Performance budget** (`src/gate_settings.rs`): `{"budgets": {"fn": {"max_times_original": 1.0, "max_ms": 0.05}, "*": …}}` is checked against the last bench of the same port version.
8. **Batch class** (`src/codegen_batch.rs`): items are passed once and kept in Rust, and `run`/`rank` use rayon `par_iter`. One boundary crossing + all cores.
9. **Ratchet and audit**: `known-failures.txt` (the gate fails once it starts passing), `known-diffs.jsonl` (intended differences; fails if they disappear), `rust/audit.jsonl` (records of enable/disable/wire/lift/gate, version and commit), `map` (ports whose original changed `changed_upstream`).
10. **Agent honesty**: `rust/RULES.md` (accumulated user corrections, included in every prompt), `trend.stalled` (3 changes with no progress → stop and ask), "Never loosen a verdict", "Review before done (review by another model/a new agent)", multi-agent claims, and the `accept_*` flag only by the user.

## Verification and measurement
CI: fmt/clippy/test, gate on all demo ports, Windows and PowerShell jobs. `action.yml` runs the gate on every push in the user's repository. `docs/tools.md` is generated from the MCP tool list by a test (`tests/tools.rs`). evals (go/py/ts textkit + heldout) and `scripts/skill-eval`.

## Anti-patterns
- Mixing a port and a bug fix in one change makes regressions indistinguishable.
- Mistaking zero tests passing for proof.
- Porting a small function alone: the FFI crossing costs more.

## Sources
- https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/skills/rust-anything/SKILL.md
- https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/docs/tools.md
- https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/gate.rs
- https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/tolerance.rs
- https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/bench.rs
- https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/selftest.rs
- https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/gate_settings.rs
