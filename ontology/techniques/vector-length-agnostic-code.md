# SVE: build fixed-length types with arm_sve_vector_bits and store them like regular batches (`vector-length-agnostic-code`)

- Category: `simd-intrinsics`
- Bottleneck: `developer-time`
- Repositories: 1

Also known as: SVE makes a fixed-length type with arm_sve_vector_bits and stores it like a normal batch, converting to the sizeless type for operations and using a full predicate (svptrue_bN)

## Cases

### [xtensor-stack/xsimd](../../analyses/xtensor-stack__xsimd.md)

- Evidence: [include/xsimd/arch/xsimd_sve.hpp · ptrue_impl / sizeless_t (XSIMD_SVE_BITS)](https://github.com/xtensor-stack/xsimd/blob/4ed4186e6a402ae5908918a4ad29415be7866664/include/xsimd/arch/xsimd_sve.hpp)
- Use in training: When building separate Graviton3 (256-bit SVE) and A64FX (512) builds, fixing the length is simple but binaries cannot be shared
- Pitfalls: -msve-vector-bits fixes the length at compile time -> that binary behaves incorrectly on machines with a different SVE length (128 vs 256/512)

```
XSIMD_INLINE svbool_t ptrue_impl(index<4>) noexcept { return svptrue_b32(); }
// xsimd stores SVE vectors as fixed-size attributed types (arm_sve_vector_bits)
```

