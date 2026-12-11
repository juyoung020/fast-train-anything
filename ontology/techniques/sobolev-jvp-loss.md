# 출력 민감도(도함수) 데이터를 무작위 방향 JVP 로 맞추는 Sobolev 손실 (`sobolev-jvp-loss`)

- 분류: `differentiation`
- 병목: `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [llnl/professor](../../analyses/llnl__professor.md)

- 근거: [src/professor/mltrainer.py · output_and_losses (forward_jacobian_vector_product, sobolev_loss)](https://github.com/llnl/professor/blob/975725b04c3bfe1233cfe448ef41852bc36ec8d0/src/professor/mltrainer.py)
- 학습에 쓰는 법: 시뮬레이터가 adjoint 민감도를 주면 대리모델 학습에 도함수 항을 더해 같은 샘플 수로 정확도를 올린다. 전체 Jacobian 대신 JVP 1회.
- 함정: --compile 이나 dataset type 3 과는 함께 못 쓴다(ValueError).

```
direction = torch.randn(data.shape[0], n_sensitivity_inputs, device=device) * direction_scale
tangent[:, :n_sensitivity_inputs, 0, 0] = direction
output, output_derivative = forward_jacobian_vector_product(model, data, tangent)
```

