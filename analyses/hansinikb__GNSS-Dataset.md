# hansinikb/GNSS-Dataset (relevance: none)

- Only an Android log dataset for GNSS spoofing detection (Fix 13,828 rows, Raw 298,363 rows, README) and pandas preprocessing scripts.
- No performance or numerical optimization techniques.
- Anti-pattern: `Basic_processing.py::generate_approx_labels` aligns the timestamps of two logs row by row with a Python while loop and `df['col'][i]=` chained assignment, and turns off warnings. A single `pandas.merge_asof` would finish the same job vectorized.
- Source: https://github.com/hansinikb/GNSS-Dataset/blob/8e8e4faf4e4df10e5e7f1c07a916c8112a498bca/Basic_processing.py
