# simd-everywhere/simde

## Overview
A header-only layer that lets x86/Arm intrinsics compile as is on other ISAs. For each function it picks, in order, native → the target ISA's equivalent instruction → GCC vector extensions → `SIMDE_VECTORIZE` (OpenMP SIMD) scalar loop.

## Speed claims
None (only the qualitative statement "no performance loss if native").

## Techniques
- `portable-simd-wrapper`: `simde/x86/sse.h` `simde_mm_add_ps` — `_mm_add_ps` / `vaddq_f32` / `wasm_f32x4_add` / `a_.f32 + b_.f32`.
- `isa-feature-tiered-kernels` (compile time): `SIMDE_*_NATIVE` macro.

## Pitfalls
- Instructions with no 1:1 counterpart (movemask, shuffle) take several instructions on Arm. Hotspots must be replaced with native code (the README recommends gradual porting).
- Using native aliases conflicts with the native headers.

## Use in training
As the first step of moving x86-only SIMD code to an Arm node, only get the build to pass and rewrite only the top profiled functions in NEON.

## Verification
`test/x86/*.c`: comparison with test vectors extracted from native.

## Sources
- https://github.com/simd-everywhere/simde/blob/761ea13f05fb401b0ebb2c5a216b56e12de2cac1/simde/x86/sse.h
- https://github.com/simd-everywhere/simde/blob/761ea13f05fb401b0ebb2c5a216b56e12de2cac1/README.md
