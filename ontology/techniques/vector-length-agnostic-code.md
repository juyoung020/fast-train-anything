# SVE 는 arm_sve_vector_bits 로 고정 길이 타입을 만들어 일반 batch 처럼 저장 (`vector-length-agnostic-code`)

- 분류: `simd-intrinsics`
- 병목: `developer-time`
- 사용 저장소: 1개

다른 이름: SVE 는 arm_sve_vector_bits 로 고정 길이 타입을 만들어 일반 batch 처럼 저장, 연산 시 sizeless 타입으로 변환·전체 술어(svptrue_bN) 사용

## 사례

### [xtensor-stack/xsimd](../../analyses/xtensor-stack__xsimd.md)

- 근거: [include/xsimd/arch/xsimd_sve.hpp · ptrue_impl / sizeless_t (XSIMD_SVE_BITS)](https://github.com/xtensor-stack/xsimd/blob/4ed4186e6a402ae5908918a4ad29415be7866664/include/xsimd/arch/xsimd_sve.hpp)
- 학습에 쓰는 법: 그래비톤3(256비트 SVE)·A64FX(512) 전용 빌드를 따로 만들 때 길이 고정이 단순하지만 바이너리 공유는 불가
- 함정: -msve-vector-bits 로 길이를 컴파일 시 고정 → 다른 SVE 길이 장비(128 vs 256/512) 에서 그 바이너리는 틀리게 동작

```
XSIMD_INLINE svbool_t ptrue_impl(index<4>) noexcept { return svptrue_b32(); }
// xsimd stores SVE vectors as fixed-size attributed types (arm_sve_vector_bits)
```

