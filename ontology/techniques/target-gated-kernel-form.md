# Choose symmetric matmul form at compile time per target from measurements: column accumulation (24 registers) vs row dot (`target-gated-kernel-form`)

- Category: `simd-intrinsics`
- Bottleneck: `instruction-throughput`, `register-pressure`
- Repositories: 1

Also known as: Choose at compile time between column accumulation (24 registers) and row dot product for symmetric matrix products, based on per-target measurements

## Cases

### [CNCKitchen/smartInfillGenerator](../../analyses/CNCKitchen__smartInfillGenerator.md)

- Evidence: [crates/filasim-core/src/mg.rs · KERNEL_COLUMN (cfg(target_arch = "wasm32") false / otherwise true), apply_k32::<COLUMN>](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/crates/filasim-core/src/mg.rs)
- Effect: AVX2 column form 1.53x, wasm simd128 row form 1.26x
- Use in training: The optimal form of the same kernel depends on SIMD width, so keep both forms via const generics and pick per target.
- Pitfalls: Comment: remeasure on both targets before changing. Wide accumulators spill on 128-bit lanes

