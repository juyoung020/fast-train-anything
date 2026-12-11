# make_hvp — 같은 점에서 여러 헤시안-벡터곱을 순방향 추적 1회로 재사용 (`hvp-forward-cache`)

- 분류: `differentiation`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [HIPS/autograd](../../analyses/HIPS__autograd.md)

- 근거: [autograd/differential_operators.py · make_hvp / hessian_tensor_product](https://github.com/HIPS/autograd/blob/0d32db035f6f35d10030299379259d4316644d04/autograd/differential_operators.py)
- 효과: claim: 벡터에 대해 원 함수의 약 4배 시간; source: autograd/differential_operators.py; conditions: hessian_tensor_product 독스트링
- 학습에 쓰는 법: CG·뉴턴형 최적화기(TRPO 자연 기울기 등)에서 같은 점의 HVP 를 여러 번 부를 때 순방향 추적을 한 번만.
- 함정: hessian(fun) 은 jacobian(jacobian) 으로 전체 행렬 — 큰 차원에선 HVP 만 써야 함

```
"""Builds a function for evaluating the Hessian-vector product at a point,
which may be useful when evaluating many Hessian-vector products at the same
point while caching the results of the forward pass."""
return _make_vjp(grad(fun), x)
```

