# ImperialCollegeLondon/PyProBE

## Overview
Battery test data processing (Polars-based). There is no numerical speedup; only the data-pipeline techniques (lazy queries, column-oriented cache) are a reference for training data preparation.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| Faster than manual pandas filtering, based on Polars | README.md | Figure only (execution_time.png), no numbers |

## Techniques
1. **LazyFrame lazy queries**: `filters.py`, `cyclers/basecycler.py::get_pyprobe_dataframe`. Pitfall: repeated get() reruns the plan, so collect first.
2. **Parquet one-time conversion cache**: `BaseCycler.process`, lz4/zstd selectable, skipped if present.
3. **Segment-number expression**: `event_expr`: diff→ne→cum_sum.

## Verification and measurement
- pytest, 2 performance notebooks (timeit).

## Anti-patterns
- Repeated lookups of lazy results.

## Sources
- https://github.com/ImperialCollegeLondon/PyProBE/blob/755bb00aa883f3b0cbaf3c225a975701fdcb08ca/pyprobe/cyclers/basecycler.py
- https://github.com/ImperialCollegeLondon/PyProBE/blob/755bb00aa883f3b0cbaf3c225a975701fdcb08ca/pyprobe/filters.py
- https://github.com/ImperialCollegeLondon/PyProBE/blob/755bb00aa883f3b0cbaf3c225a975701fdcb08ca/docs/source/examples/maximising-performance.ipynb
