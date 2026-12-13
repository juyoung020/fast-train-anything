# K-Dense-AI/scientific-agent-skills analysis (relevance: partial)
177 scientific agent skills (commit `06ce43d`). Only one is relevant: `skills/optimize-for-gpu`.

## Techniques (methodology)
1. **Start from the least invasive layer**: acceleration mode (cudf.pandas, cuml.accel) → native → custom kernels. PyTorch/JAX code stays within that (removing host round trips, compilation, mixed precision, batching).
2. **Contract and baseline first**: representative inputs and tolerances, measure the full path, record hardware and versions.
3. **Synchronized benchmarks**: after warmup, `cupyx.profiler.benchmark(n_warmup=10, n_repeat=100)`, and distinguish peak memory from pool-held memory.
4. **Approximate algorithms with accuracy** (recall@k).
5. **Regression tests for documentation code** `tests/optimize-for-gpu/test_documented_algorithms.py`.

## Implications for the training speedup skill
The procedural skeleton of the training-fast-anything skill (contract → measure → fit → least invasive → verify → benchmark) and the doc-example CI test approach are directly useful as references.

## Sources
- https://github.com/K-Dense-AI/scientific-agent-skills/blob/06ce43d059369d7e1d7c3dad9f9df57c120f9368/skills/optimize-for-gpu/SKILL.md
- https://github.com/K-Dense-AI/scientific-agent-skills/blob/06ce43d059369d7e1d7c3dad9f9df57c120f9368/tests/optimize-for-gpu/test_documented_algorithms.py
