# toeverything/AFFiNE (relevance: none)

- A knowledge-base and whiteboard app (a TypeScript and Rust napi module). Unrelated to training and simulation.
- One small habit worth noting: `packages/backend/native/benchmark/index.js` first **checks with `assert.strictEqual` that the Rust token counter and tiktoken give the same results**, and then compares speed with tinybench (100 runs, warmup). A pattern directly usable when benchmarking a ported kernel.
- Front-end graphics computations are wrapped with the Performance API's mark/measure for instrumentation (`blocksuite/framework/std/src/gfx/perf.ts::measureOperation`).
- Source: https://github.com/toeverything/AFFiNE/blob/6de1c7336e00f563cd35607ba5f213035ed6bda2/packages/backend/native/benchmark/index.js
