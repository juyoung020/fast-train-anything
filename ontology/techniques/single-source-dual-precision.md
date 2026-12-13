# Generate FP64/FP32 from one source (`single-source-dual-precision`)

- Category: `precision`
- Bottleneck: `correctness-risk`, `fp64-throughput`
- Repositories: 2

Also known as: Compile the same source at two precisions via a REAL=float/double macro / Switch the whole build between FP32/FP64 with one typedef

## Cases

### [juyoung020/jsbsim-f16-cuda](../../analyses/juyoung020__jsbsim-f16-cuda.md)

- Evidence: [jsbsim_f16_cuda/fused_core.py · dict(REAL="float", SQRT="sqrtf", ...) / dict(REAL="double", SQRT="sqrt", ...)](https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/jsbsim_f16_cuda/fused_core.py)
- Use in training: Train with the fp32 kernel and validate with the fp64 kernel from the same source, matching the reference to 1e-13.

### [radarsimx/radarsimpy](../../analyses/radarsimx__radarsimpy.md)

- Evidence: [src/radarsimpy/includes/type_def.pxd · float_t](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/src/radarsimpy/includes/type_def.pxd), [CHANGELOG.md · float_t in type_def.pxd now sets the precision of the whole package](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/CHANGELOG.md)
- Use in training: Produce an FP64 reference build and an FP32 fast build from the same source for accuracy A/B
- Pitfalls: The double build also changes mesh-geometry precision, so results differ from the baseline (CHANGELOG)

