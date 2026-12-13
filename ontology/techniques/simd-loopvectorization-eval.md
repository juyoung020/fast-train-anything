# Expression-tree evaluation with LoopVectorization (turbo) SIMD + Bumper bump allocator (experimental) (`simd-loopvectorization-eval`)

- Category: `vectorization`
- Bottleneck: `instruction-throughput`, `memory-capacity`
- Repositories: 1

Also known as: LoopVectorization (turbo) SIMD + Bumper bump allocator for expression-tree evaluation (experimental)

## Cases

### [astroautomata/PySR](../../analyses/astroautomata__PySR.md)

- Evidence: [pysr/sr.py · turbo: bool = False, bumper: bool = False](https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/pysr/sr.py)
- Use in training: When evaluating small expressions/policies over many data rows, eliminate allocation cost with SIMD and temp buffer reuse.
- Pitfalls: Some operators unsupported; experimental feature

