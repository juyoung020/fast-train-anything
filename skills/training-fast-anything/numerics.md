# Numeric equivalence

`tfa verify` sets each element's limit from the reference itself: truth is the reference run in high precision, and the baseline also records it in the program's precision (`lowp`). An element passes when `|native - truth| <= 2 x |lowp - truth| + 4 ULP`. A tensor without a `lowp` record uses its largest `|lowp - truth|`; with neither, the dtype default applies:

| dtype | atol | rtol | ULP |
|---|---|---|---|
| f64 | 1e-12 | 1e-12 | 4 |
| f32 | 1e-6 | 1e-6 | 4 |
| f16 / bf16 | 1e-2 | 1e-2 | 2 |
| ints, bool, indices | exact | | |

NaN and ±inf positions must match. A difference larger than the limit is fixed in the code (formula, index, reduction order); limits are not set by hand.

Precision changes, algorithmic changes or different batch sizes are judged by training outcome at equal wall-clock (L4), not by this rule.
