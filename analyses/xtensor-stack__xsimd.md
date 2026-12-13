# xtensor-stack/xsimd

## Overview
A header-only library that wraps SIMD in `batch<T, Arch>` value types. ISA-specific implementations are overloaded by a tag argument such as `requires_arch<neon>`, and if the higher ISA lacks one, it falls back along the inheritance chain (neon64→neon→common).

## Speed claims
None (no numbers in the README).

## Techniques
1. **Tag-dispatch wrapper** (`portable-simd-wrapper`): `broadcast(T, requires_arch<neon>)` of `include/xsimd/arch/xsimd_neon.hpp` and so on. Pitfall: a missing implementation silently goes to common (a scalar loop).
2. **Run-time ISA selection** (`isa-feature-tiered-kernels`): `docs/source/api/dispatching.rst`:
   ```cpp
   auto dispatched = xsimd::dispatch<xsimd::arch_list<xsimd::avx2, xsimd::sse2>>(sum{});
   ```
   Each ISA version lives in a cpp compiled with its own flag.
3. **SVE fixed length** (`vector-length-agnostic-code`): `xsimd_sve.hpp`: stored as `arm_sve_vector_bits` fixed types, converted to sizeless for operations, and `svptrue_b32()` full predicate. The binary cannot be shared with SVE hardware of a different length.
4. **Vector math** (`vector-math-library`): `xsimd_common_math.hpp`, `xsimd_rem_pio2.hpp`.

## Verification and measurement
`test/test_basic_math.cpp`, CI benchmark workflow `.github/workflows/benchmark.yml`.

## Anti-patterns
If a higher-ISA implementation is missing, a performance cliff appears without warning: check by disassembly.

## Sources
- https://github.com/xtensor-stack/xsimd/blob/4ed4186e6a402ae5908918a4ad29415be7866664/docs/source/api/dispatching.rst
- https://github.com/xtensor-stack/xsimd/blob/4ed4186e6a402ae5908918a4ad29415be7866664/include/xsimd/arch/xsimd_sve.hpp
- https://github.com/xtensor-stack/xsimd/blob/4ed4186e6a402ae5908918a4ad29415be7866664/include/xsimd/arch/xsimd_neon.hpp
