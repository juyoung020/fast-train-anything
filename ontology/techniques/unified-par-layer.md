# Put rayon parallel and sequential fallback (no wasm threads) behind two helpers for one code path, passing only elementwise ops so results match (`unified-par-layer`)

- Category: `cpu-parallel`
- Bottleneck: `correctness-risk`, `developer-time`
- Repositories: 1

Also known as: Concentrate rayon parallelism and sequential fallback (no wasm threads) in two helpers for a single code path; only elementwise ops pass through, so results are identical

## Cases

### [CNCKitchen/smartInfillGenerator](../../analyses/CNCKitchen__smartInfillGenerator.md)

- Evidence: [crates/filasim-core/src/par.rs · each_chunk_mut / axpy / xpby / dot (chunks of NODE_CHUNK)](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/crates/filasim-core/src/par.rs)
- Use in training: Parallel abstraction layer guaranteeing identical results across CPU/WASM builds with or without threads.
- Pitfalls: Reductions do not go through these helpers (to keep parallel and sequential bit-identical)

