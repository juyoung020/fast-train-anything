# tinygrad/tinygrad — a small tensor compiler

Commit `2fd7d3f80f6e58c9a7c04510e8c499c2cb12305d`.

## Techniques
1. **Measured beam search** (`measured-beam-search-early-stop`): `search.py::beam_search`: candidate actions are compiled in parallel in a process pool (10 s timeout, uop limit 3000), identical binaries removed, those exceeding the minimum amount of computation by 1000x removed, measurement aborted if over 3x the current best, finish if the improvement is under 0.01µs, and results cached on disk.
2. **Measure with L2 flushed** (`l2-flush-before-timing`).
3. **Hand rules** (`rule-based-schedule-fallback`): `heuristic.py`: TC → matvec (8 threads per row, 4 rows per thread, block 4) → small-output reduction local 16 groups → upcast 3/4 (up to 32).
4. **Tensor-core padding** (`pad-strides-to-alignment`): TC_OPT=2, BEAM PADTO 32.
5. **TinyJit** (`cuda-graph-capture`): captures on the second call and replays afterward.
6. **Arena memory planning** (`liveness-buffer-reuse`): `memory.py`: TLSF suballocation, separate copy/compute buffer lanes (preventing false dependencies), and extended lifetime of copy buffers.

## Use in training
When building your own kernel-tuning tool: parallel compilation, early stopping, binary deduplication and caching. Capture training steps on the second call.

## Anti-patterns
Reusing the same pool for copy and compute buffers → the overlap collapses.

## Sources
- https://github.com/tinygrad/tinygrad/blob/2fd7d3f80f6e58c9a7c04510e8c499c2cb12305d/tinygrad/codegen/opt/search.py
- https://github.com/tinygrad/tinygrad/blob/2fd7d3f80f6e58c9a7c04510e8c499c2cb12305d/tinygrad/codegen/opt/heuristic.py
- https://github.com/tinygrad/tinygrad/blob/2fd7d3f80f6e58c9a7c04510e8c499c2cb12305d/tinygrad/engine/jit.py
- https://github.com/tinygrad/tinygrad/blob/2fd7d3f80f6e58c9a7c04510e8c499c2cb12305d/tinygrad/codegen/memory.py
