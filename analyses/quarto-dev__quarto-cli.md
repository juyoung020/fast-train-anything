# quarto-dev/quarto-cli

## Overview
A Pandoc-based document publishing CLI. The actual computation belongs to external engines, so relevance is partial: the cache that avoids recomputation and the zero-cost instrumentation are useful.

## Speed claims
None.

## Techniques
1. **Content-hash freezing** (`src/command/render/freeze.ts::freezeExecuteResult/defrostExecuteResult`, `src/core/sass/cache.ts::SassCache`, `src/core/jupyter/filtered-notebook-cache.ts`): skip re-execution if the input hash is the same, md5 after LF normalization.
2. **Zero-overhead instrumentation when off** (`src/core/performance/function-times.ts::makeTimedFunction`): returns the original function if the environment variable is absent. Cache-hit counters, Perfetto conversion.

## Verification and measurement
Per-function Stats and cache counters. No benchmark numbers.

## Anti-patterns
The freeze hash looks only at input file contents (estimated: misses changes to external data).

## Sources
- https://github.com/quarto-dev/quarto-cli/blob/3884a5a2af5e4e485c86ae6536ea93ac3cd06246/src/command/render/freeze.ts
- https://github.com/quarto-dev/quarto-cli/blob/3884a5a2af5e4e485c86ae6536ea93ac3cd06246/src/core/sass/cache.ts
- https://github.com/quarto-dev/quarto-cli/blob/3884a5a2af5e4e485c86ae6536ea93ac3cd06246/src/core/jupyter/filtered-notebook-cache.ts
- https://github.com/quarto-dev/quarto-cli/blob/3884a5a2af5e4e485c86ae6536ea93ac3cd06246/src/core/performance/function-times.ts
- https://github.com/quarto-dev/quarto-cli/blob/3884a5a2af5e4e485c86ae6536ea93ac3cd06246/src/core/performance/perfetto-utils.ts
