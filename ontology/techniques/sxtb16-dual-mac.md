# int8 4개를 SXTB16으로 16비트 2쌍으로 펼쳐 SMLAD 한 번에 MAC 2개(DSP 확장) (`sxtb16-dual-mac`)

- 분류: `simd-intrinsics`
- 병목: `instruction-throughput`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [ARM-software/CMSIS-NN](../../analyses/ARM-software__CMSIS-NN.md)

- 근거: [Source/NNSupportFunctions/arm_nn_mat_mult_nt_t_s8.c · arm_nn_mat_mult_nt_t_s8](https://github.com/ARM-software/CMSIS-NN/blob/f71cc0028b81cfc68e9251368e0fc35d62cf15ff/Source/NNSupportFunctions/arm_nn_mat_mult_nt_t_s8.c)
- 학습에 쓰는 법: 벡터 유닛 없는 MCU에서 int8 내적을 32비트 레지스터 안 SIMD로
- 함정: 2x2 출력 블록(res00..res11)으로 로드 재사용 — 레지스터 13개 남짓인 M코어에선 이 이상 키우면 스필

```
val1 = arm_nn_read_s8x4_ia((const int8_t **)&rhs_ptr);
val2 = SXTB16(val1);            // 짝수 바이트 -> 16비트 2개
val1 = SXTB16_RORn(val1, 8);    // 홀수 바이트
res00 = SMLAD(val3, val2, res00);   // 2 MAC
res00 = SMLAD(val0, val1, res00);
```

