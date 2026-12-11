# 부호 있는 int4 쌍을 'shl (`int4-nibble-shift-unpack`)

- 분류: `quantization`
- 병목: `instruction-throughput`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [ARM-software/kleidiai](../../analyses/ARM-software__kleidiai.md)

- 근거: [kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4cxp/kai_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod.c · kai_run_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod (inline asm)](https://github.com/ARM-software/kleidiai/blob/22b017192033ee1d2189935b01c678fa3d7faa4d/kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4cxp/kai_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod.c)
- 학습에 쓰는 법: CPU 에서 4비트 양자화 정책·LLM 추론 시 부호 확장 명령 없이 니블을 바로 dot product 에 투입
- 함정: 가중치를 미리 '부호 있는 니블 + s1s0 순서' 로 패킹해야 성립(rhs_pack_nxk_qsi4cxp_qs4cxs1s0)
- 함정: int32 누산기가 16배 커지므로 k 가 매우 크면 오버플로 여유 확인(추정)

```
"movi v5.16b, #0xf0\n"
"shl v24.16b, v0.16b, #0x4\n"
"and v0.16b, v0.16b, v5.16b\n"
".inst 0x4e9c9704  // sdot v4.4s, v24.16b, v28.16b\n"
".inst 0x4e949404  // sdot v4.4s, v0.16b, v20.16b\n"
```

