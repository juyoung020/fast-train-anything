# FP8 학습 동적 스케일 입도 레시피 — 텐서별(cuBLAS) (`fp8-dynamic-scaling-granularity`)

- 분류: `low-precision-training`
- 병목: `numerical-drift`, `tensor-core-underuse`
- 사용 저장소: 1개

다른 이름: FP8 학습 동적 스케일 입도 레시피 — 텐서별(cuBLAS), 행별(CUTLASS rowwise), 행별 + 가중치 기울기만 고정밀(ROWWISE_WITH_GW_HP)

## 사례

### [pytorch/ao](../../analyses/pytorch__ao.md)

- 근거: [torchao/float8/config.py · Float8LinearRecipeName / Float8LinearConfig](https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/float8/config.py)
- 효과: claim: 행별 FP8 학습 1.34~1.43배(2k H100); source: README.md; conditions: 블로그 링크 수치
- 학습에 쓰는 법: 정확도 문제가 생기면 텐서별 → 행별 → 가중치 기울기 고정밀 순으로 입도를 올린다
- 함정: round_scales_to_power_of_2 옵션: 스케일을 2의 거듭제곱으로 내려 곱셈 반올림 오차 제거
- 함정: pad_inner_dim: FP8 GEMM 정렬(16 배수)을 위해 내부 차원 패딩

```
TENSORWISE = "tensorwise"   # dynamic per-tensor scaling with the cuBLAS tensorwise kernel
ROWWISE = "rowwise"         # dynamic rowwise scaling with the CUTLASS rowwise kernel
#   output_hp = input_fp8_rowwise_dim0 @ weight_t_rowwise_dim1
#   grad_input_hp = grad_output_fp8_rowwise_dim0 @ weight_fp8_tensorwise
ROWWISE_WITH_GW_HP = "rowwise_with_gw_hp"
```

