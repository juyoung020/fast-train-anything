# deepseek-ai/smallpond
A DuckDB+3FS data-processing DAG (no resident service). After `repartition(hash_by)`, per-partition `partial_sql`. GraySort of 110.5 TiB in 30 min 14 s (3.66 TiB/min, 50+25 nodes).
- prefix-bit-bucket-shuffle: treat the first 2 bytes of the key as a uint16 for a bucket shuffle → sort within partitions (choice of polars/arrow/duckdb).
- zero-copy-framework-interop: read gensort output from /dev/shm and turn it into a fixed-width binary array with `arrow.Array.from_buffers` without copying.
Use in training: make data preprocessing (deduplication, shuffle) partition-independent jobs.
Source: https://github.com/deepseek-ai/smallpond/blob/52ecc5e45535c7448f848bcb45b0da00d9484f81/benchmarks/gray_sort_benchmark.py
