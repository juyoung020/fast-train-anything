# 비교 결과를 set.gtu.s32.bf16x2 → prmt → dp4a 로 비트마스크에 모아 한 번만 스캔하고 (`bitmask-ffs-compaction`)

- 분류: `simd-intrinsics`
- 병목: `branch-divergence`, `instruction-throughput`
- 사용 저장소: 1개

다른 이름: 비교 결과를 set.gtu.s32.bf16x2 → prmt → dp4a 로 비트마스크에 모아 한 번만 스캔하고, __ffs(mask)/mask&=mask-1 로 적중 원소만 공유메모리에 기록

## 사례

### [deepseek-ai/DeepSelect](../../analyses/deepseek-ai__DeepSelect.md)

- 근거: [csrc/cuda_kernels/common_parts.cuh · scan_segs (set.gtu.s32.bf16x2, prmt.b32, dp4a.s32.s32, __ffs)](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh)
- 학습에 쓰는 법: 스트림 압축(필터) 커널에서 두 번 스캔(카운트+쓰기) 대신 마스크 한 번+비트 순회.
- 함정: .gtu 는 NaN 도 적중 — 의도적으로 NaN 검출에 사용.

```
"set.gtu.s32.bf16x2 r0, %1, %3;\n"
"prmt.b32 ind, r0, r1, 0x7531;\n"
"dp4a.s32.s32 nib, ind, 0xF8FCFEFF, 0;\n"
"mad.lo.u32 %0, %0, 16, nib;\n"
...
uint32_t e = __ffs(mask) - 1u; mask &= mask - 1u;
```

