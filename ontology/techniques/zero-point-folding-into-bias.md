# 입력 영점 기여(lhs_offset x 가중치 행 합)를 바이어스에 미리 접어 내부 루프에서 영점 덧셈 제거 (`zero-point-folding-into-bias`)

- 분류: `quantization`
- 병목: `instruction-throughput`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [ARM-software/CMSIS-NN](../../analyses/ARM-software__CMSIS-NN.md)

- 근거: [Source/NNSupportFunctions/arm_nn_mat_mult_nt_t_s8.c · arm_nn_mat_mult_nt_t_s8 (ARM_MATH_DSP)](https://github.com/ARM-software/CMSIS-NN/blob/f71cc0028b81cfc68e9251368e0fc35d62cf15ff/Source/NNSupportFunctions/arm_nn_mat_mult_nt_t_s8.c)
- 학습에 쓰는 법: int8 정책 추론에서 (x - zx)·W 를 x·W - zx·sum(W) 로 분해해 합을 미리 계산
- 함정: 행 합은 가중치가 상수면 오프라인으로 미리 계산 가능(여기선 호출마다 계산)

```
for (int32_t x = 0; x < rhs_cols; ++x) {
    lhs_offset_contribution0 += rhs[x];
    lhs_offset_contribution1 += rhs[x + rhs_cols];
}
lhs_offset_contribution0 *= lhs_offset;
if (bias) lhs_offset_contribution0 += bias[rhs_rows_idx];
int32_t res00 = lhs_offset_contribution0;   // 누산기 초기값으로 사용
```

