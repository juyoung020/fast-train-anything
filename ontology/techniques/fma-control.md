# Verification build with --fmad=false (`fma-control`)

- Category: `precision`
- Bottleneck: `correctness-risk`, `instruction-throughput`, `numerical-drift`
- Repositories: 5

Also known as: --fmad=false for bit-level match of GPU results with host C / Build the fused kernel with --fmad=false and _rn intrinsics so it matches the Python reference path bit for bit / Explicitly allow FMA with @muladd / Round multiply and add separately with --fmad=false (close to reference torch) / fmad switch (reference is --fmad=false), CHEAP_CTRL f32 approximate pow

## Cases

### [ECLIPSE-AI4Science/gradsolve](../../analyses/ECLIPSE-AI4Science__gradsolve.md)

- Evidence: [gradsolve/cuda/cuda_rodas5p.py · build(fmad=True/False)](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/cuda_rodas5p.py), [gradsolve/cuda/kernels/tsit5_template.cu.in · -DCHEAP_CTRL](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/kernels/tsit5_template.cu.in)
- Use in training: Validation builds disable FMA and compare bit-for-bit with the reference; training builds allow approximations.
- Pitfalls: CHEAP_CTRL breaks bit-exact match with the oracle

```
// -DCHEAP_CTRL swaps the per-step f64 pow for an f32 approx (opt-in, NOT oracle-bit-parity).
```

### [ModelCloud/GPTQModel](../../analyses/ModelCloud__GPTQModel.md)

- Evidence: [gptqmodel_ext/gptq_block/gptq_block.cu · block_update_kernel (comment "The host compiles with --fmad=false")](https://github.com/ModelCloud/GPTQModel/blob/1165802e35751d3914929233385057207e74079a/gptqmodel_ext/gptq_block/gptq_block.cu)
- Use in training: When a ported kernel needs a bitwise check against a reference, disable FMA contraction and set the rounding mode explicitly

```
// Keep the eager column order, round-to-nearest-even and separate
// multiply/subtract operations. The host compiles with --fmad=false.
```

### [gyuLee21/2026_AI_Pilot_Challenge-1st_Solution](../../analyses/gyuLee21__2026_AI_Pilot_Challenge-1st_Solution.md)

- Evidence: [cuda_fdm/tests/cuda_rt.py · --fmad=false](https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/tests/cuda_rt.py)
- Use in training: During port validation disable FMA for zero-error comparison with host, then enable and compare.
- Pitfalls: disabling FMA is slightly slower

### [juyoung020/jsbsim-f16-cuda](../../analyses/juyoung020__jsbsim-f16-cuda.md)

- Evidence: [jsbsim_f16_cuda/fused_core.py · NVRTC_OPTS](https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/jsbsim_f16_cuda/fused_core.py)
- Effect: claim: Kernel vs torch state difference relative 5.3e-14; source: docs/benchmarks.md; conditions: float64
- Use in training: Disable FMA in validation builds to stay bit-close to the reference and remove mismatches on rounding-sensitive paths such as saturation branches.
- Pitfalls: Disabling FMA may be slightly slower (estimate). Whether to enable it in training builds is decided separately

```
NVRTC_OPTS = ["-std=c++17", "--fmad=false"]
```

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- Evidence: [src/solvers/dgsem/calc_volume_integral.jl · @muladd begin](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dgsem/calc_volume_integral.jl)
- Use in training: In a language where FMA is off by default (Julia), turn it on per hot file and turn it off for bit-comparison verification

```
# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance ... we need to opt-in explicitly.
```

