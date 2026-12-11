# FMA 지연을 숨기려면 독립 누산기 수 ≥ 지연 x 파이프 수(Neoverse V2 FMLA 4사이클, V 파이프 4개) (`fma-latency-multi-accumulator`)

- 분류: `simd-intrinsics`
- 병목: `instruction-throughput`, `latency-bound`
- 사용 저장소: 1개

## 사례

### [ARM-software/acle](../../analyses/ARM-software__acle.md)

- 근거: [https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/AArch64/AArch64SchedNeoverseV2.td · V2Wr_VFMA Latency = 4; V2Rd_VFMA SchedReadAdvance<2>; V2UnitV = V0..V3](https://github.com/ARM-software/acle/blob/6060ef0ad493b55d028ef1ccb8054dbdb6c9e6b6/https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/AArch64/AArch64SchedNeoverseV2.td), [neon_intrinsics/advsimd.md · vfmaq_f32](https://github.com/ARM-software/acle/blob/6060ef0ad493b55d028ef1ccb8054dbdb6c9e6b6/neon_intrinsics/advsimd.md)
- 학습에 쓰는 법: ARM CPU에서 내적·GEMV 루프를 언롤해 vfmaq 누산기 8개 이상으로
- 함정: 추정: 누산기 포워딩(ReadAdvance 2)으로 같은 누산기 사슬 지연이 2 → 파이프 4개 포화에 독립 누산기 8개 이상
- 함정: 누산기 하나로 내적하면 최대 처리량의 1/8 이하(추정)

```
def V2UnitV   : ProcResGroup<[V2UnitV0, V2UnitV1, V2UnitV2, V2UnitV3]>;
def V2Wr_VFMA : SchedWriteRes<[V2UnitV]> { let Latency = 4; }
def V2Rd_VFMA : SchedReadAdvance<2, [V2Wr_VFM, V2Wr_VFMA]>;
```

