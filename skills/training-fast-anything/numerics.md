# Numeric equivalence policy

Optimized training code rarely reproduces bits (FMA, reduction order, vector width, TF32). tfa therefore judges **numerical equivalence**, dtype by dtype, never "close enough by eye".

| dtype | atol | rtol | ULP |
|---|---|---|---|
| f64 | 1e-12 | 1e-12 | 4 |
| f32 | 1e-6 | 1e-6 | 4 |
| f16 / bf16 | 1e-2 | 1e-2 | 2 |
| ints, bool, indices, masks, shapes, dtypes, strings | exact | | |

An element passes when `|e-a| <= atol + rtol*scale` **or** its ULP distance is within the limit. `scale` is `|e|` per element; peak-relative mode uses `max|e|` over the tensor (good for outputs with tiny entries next to huge ones) and is reported as loosened. NaN positions must match; ±inf exact; `-0` equals `0` unless `strict_zero_sign`. `3` vs `3.0` is a type mismatch. Plain JSON floats use f64 unless `json_float_dtype` says otherwise.

Tolerances above 1e-3 need `--allow-large-tolerance` — a user decision. Tolerances live in `unit.json`; command-line overrides on `diff` are shown as LOOSENED and ignored by `gate`.

## Cause labels
- `small_float_drift` (within 100x tolerance): summation order, FMA, TF32/fast-math. Fix the order (pairwise/Kahan, same reduction tree) or ask the user.
- `large_error`: a real bug.
- `nan_swallowed`: a nan_to_num/clamp the original lacks.
- `nan_mismatch` / `nan_introduced` / `inf_mismatch`: special-value behaviour changed.
- `dtype`, `shape`, `int_mismatch`, `int_vs_float`, `missing_error`, `unexpected_error`, `length`, `missing_key`.

## Ratchets
`known-failures.txt`: ids allowed to fail; one that starts passing fails the diff until removed. `known-diffs.jsonl` (`{"id","path","cause"}`): intended differences; one that disappears fails. Both are user decisions.

## Results that change on purpose
Precision changes, algorithmic changes or different batch sizes are judged by training outcome at equal wall-clock (deterministic evaluation, same seeds, several seeds), not by this policy.
