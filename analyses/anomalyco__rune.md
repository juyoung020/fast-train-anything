# anomalyco/rune (relevance: none, only the measurement methodology is a reference)

- A native UI framework written in Rust. Unrelated to training. However, `perf/streaming-commit.md` is a model measurement report.
  - Measurement method: per-revision perf binaries are run as **7 pairs in alternating order**. One warmup per binary is discarded, and time advances deterministically (no sleep). The median and range of p50/p95 and the machine load are recorded together (`scripts/bench-streaming-commit.py`).
  - Decision criterion: not time but an **exact allocation-count budget** (`--check`). Result: 169 → 118 allocations/commit (-30.2 %), p50 -3.2~5.7 %. Batches with high load were left as having reached no conclusion.
- Use in training: measure before and after an optimization with ABAB alternation. Use deterministic counts such as the number of launches, synchronizations and recompilations as CI regression criteria.
- Source: https://github.com/anomalyco/rune/blob/4262ca1a28ff4dc247810d8b9ba00a9789755459/perf/streaming-commit.md
