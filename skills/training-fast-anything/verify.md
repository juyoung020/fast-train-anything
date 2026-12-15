# Verification — the correctness gate

`tfa verify` is the only process that reads truth. It stages inputs in `verify_in/`, runs the native binary
(`--run native/run`, a separate process started with `--fta-verify`), compares `verify_out/` with truth, and is the
sole writer of `native/status.json`. Details of every run: `.tfa/verify.json`.

| layer | what | pass |
|---|---|---|
| L1 | one contract case = a few kernels on recorded inputs, at the spec's problem size | every element `|native − ref_hi| ≤ 2·|ref_lowp − ref_hi| + 4 ULP(dtype, |ref_hi|)`; integer/bool buffers exact |
| L2 | `l2/seed<s>`: whole training iterations from recorded state, recorded RNG injected | calls `< horizon.h` element-wise like L1; later calls pooled per tensor, two-sample KS p ≥ 0.01 |
| L3 | `l3`: statistics of a run (spec `invariants`: `ep_return`, `ep_len`, `inv/*`) | KS p ≥ 0.01 per invariant |
| L4 | training outcome (`tfa train-eq`, background, after the end measurement) | same samples: `mean(native) ≥ mean(ref) − delta·|mean(ref)|` (final metric = mean of the last 10 % of logged rows); same wall time reported |

## Files (`.tfa/baseline/`, written by `tfa baseline`)

| file | content |
|---|---|
| `truth/seed<v>.safetensors` | ref_hi; tensors `<fn>/in/<arg>@<call>`, `<fn>/out/<pos>@<call>`. The smallest seed is the visible one |
| `truth_lowp/seed<v>.safetensors` | same names, reference re-run at low precision. Missing for a seed → the visible seed's per-tensor max error; missing entirely → fixed table (`numerics.rs`) |
| `heldout/seed<s>.safetensors` | other seeds, same names, hi only. **Required**: without held-out truth no L1 case can pass |
| `rng/seed<s>.safetensors` | `<site>@<call>` draws for injection |
| `truth/l3.safetensors` | L3 samples, one tensor per invariant name |
| `horizon.json` | `h`: calls of the env-step function that stay exactly comparable. Missing → every L2 call is compared element-wise |

L2 compares the outputs (`<fn>/out/*@c`) of every spec `step_fns` entry with `clock: env_step` present in that seed's truth file.

## Staged cases (`verify_in/`, inputs only — never expected values)

- `cases.json` = `StagedCases`; `inputs/<case>.safetensors` (`/` in a case name becomes `_`); `rng/seed<s>.safetensors`.
- Buffer keys are `<buffer>` or a row key `<buffer>[i]` (row i of the first dimension), in logical row-major layout. Outputs use the same keys.
- Per L1 case: `<case>` (visible seed), `<case>~env<e>` (env e's inputs replaced by another env's: every other env must keep its own result; env e must follow its new inputs unless the case injects RNG; only buffers with an `n_env` axis are compared, since batch-wide results such as summed gradients and optimizer state change with any env's inputs), `<case>~h<s>` per held-out seed.
- Every L1 entry in `cases.json` also carries `index` (the contract case's enclosing `repeat` index, e.g. rollout step t; default 0) and `rng_calls` (`{<site>: <call>}` for every RNG site of the case's kernels: inject `rng/seed<s>.safetensors` tensor `<site>@<call>`; sites the contract case does not list use call 0). The same values apply to `~env` and `~h<s>` variants (RNG names are seed-independent).
- L2 `l2/seed<s>`: inputs = contract buffers with a `truth` field, at call 0; `outputs` = truth names to record; `iters` = spec `k`.
- L3 `l3`: `outputs` = invariant names.
- Replay (`--replay m,..`, oracle mixing): `replay/<case>.safetensors` holds the expected outputs of each case of a replayed module (output keys); `replay/truth/`, `replay/heldout/` hold the recorded runs for L2/L3.

## Binary output (`verify_out/`)

- `verify_out/<case>.safetensors` with every staged output key, prefilled with sentinels (NaN for floats, 0xA5 bytes otherwise) before the case runs.
- L2: `verify_out/l2/seed<s>.safetensors` (keys = truth names). L3: `verify_out/l3.safetensors`.
- `verify_out/DONE` = `VerifyDone`, written last. `--run` deletes the old `verify_out/` first; a `DONE` older than `cases.json` fails.

## What fails, with its hint

- sentinel left → output never written (all or part of it); output equal to its in-place input → kernel did not run
- wrong shape → the problem size is fixed by the spec (contract dims ≠ spec `problem_size` fails before anything runs)
- only env e differs → per-env indexing; changing env e changed env f → cross-batch leakage
- env e ignores its new inputs → cached result; heldout only → result does not depend on inputs (cached / seed-overfit)
- close but beyond tolerance → accumulate in fp32 / follow the reference's operation order

Failure output (≤ 10 lines): `FAIL <layer> <module>.<case> buffer=… env=… first_bad=… err=… (limit …)`, `owner:` file, `reproduce:` command, `hint:`.

## status.json

- Only an authoritative `tfa verify` raises `pass`: full case set (no `--case`, no `--fast`), no flags off, no replay. A case passes only when all its variants (visible, env, every held-out seed) pass.
- `--fast` (deterministic half of each module's cases, no held-out, L1 only) and `--case <c>[#env]` can only clear `pass`.
- Runs with `--flags-off` or `--replay`, and every `tfa bisect` trial, never write it.
- Its sha is kept in `.tfa/status.sha256` (another `--status` file keeps it next to itself as `<file>.sha256`); a status changed by anyone else is reset to all-fail on the next run.

`tfa bisect --flags all` narrows a failure to the minimal set of `FTA_OFF` flags and the fastest passing build; `tfa bisect --modules all` replays the other modules to isolate the failing one.
