# Mass-generate MR×NR, ld64/ld128, acc2/acc4 variants from xngen templates (.c.in/.S.in), pick by benchmark (`generated-simd-kernel`)

- Category: `codegen`
- Bottleneck: `compute-bound`, `developer-time`, `instruction-throughput`
- Repositories: 2

Also known as: Generate with @generated hand-coded equivalent SIMD (@turbo) kernels per variable count + precompute primitive variables / Mass-generate MR x NR, ld64/ld128, acc2/acc4 variants from xngen templates (.c.in/.S.in) and pick by benchmark

## Cases

### [google/XNNPACK](../../analyses/google__XNNPACK.md)

- Evidence: [src/f32-gemm/1x8-aarch64-neonfma-ld128-acc4.S.in · acc4 variant template](https://github.com/google/XNNPACK/blob/02219f6ad576c6f923871d1b9195f2c5fa006cac/src/f32-gemm/1x8-aarch64-neonfma-ld128-acc4.S.in), [tools/xngen.py · xngen](https://github.com/google/XNNPACK/blob/02219f6ad576c6f923871d1b9195f2c5fa006cac/tools/xngen.py)
- Use in training: Generate tile/unroll/accumulator-count combinations and pick per machine by measurement

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- Evidence: [src/solvers/dgsem_structured/dg_3d_turbo.jl · flux_differencing_kernel_turbo!](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dgsem_structured/dg_3d_turbo.jl), [src/auxiliary/mock_turbo.jl · macro turbo (@simd-equivalent substitute when LoopVectorization is absent)](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/auxiliary/mock_turbo.jl)
- Use in training: Precompute expensive values such as conservative-to-primitive conversion and logs per node and reuse in the pair loop, auto-generating unrolled code per variable count
- Pitfalls: LoopVectorization does not support ForwardDiff Dual -> fallback path under AD

