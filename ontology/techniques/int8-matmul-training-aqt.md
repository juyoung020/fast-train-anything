# 양자화 einsum: 피연산자 int8 로 lax.dot_general(preferred_element_type=int32) (`int8-matmul-training-aqt`)

- 분류: `low-precision-training`
- 병목: `compute-bound`, `tensor-core-underuse`
- 사용 저장소: 1개

다른 이름: 양자화 einsum: 피연산자 int8 로 lax.dot_general(preferred_element_type=int32), 서로 다른 int dtype 은 최소 공통형으로 맞춤(자동 int32 승격 방지), 그래디언트도 int8 옵션

## 사례

### [google/praxis](../../analyses/google__praxis.md)

- 근거: [praxis/layers/quantization/operations.py · dot_general_int, custom_einsum, aqt_einsum](https://github.com/google/praxis/blob/ed80fc4dae7dcbbd243c45ca971064cca8c949b6/praxis/layers/quantization/operations.py)
- 학습에 쓰는 법: int8 MXU 2배 처리량(v5e/v6e)을 학습에 사용

```
# XLA will automatically cast operands with non-matching dtypes up to
# int32, which is often suboptimal.
```

