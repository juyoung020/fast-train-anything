# odeint 를 원시연산으로, 기울기는 [y, vjp_y, vjp_t, vjp_args] 확장 상태를 역방향 적분 (`odeint-adjoint-augmented`)

- 분류: `differentiation`
- 병목: `activation-memory`
- 사용 저장소: 1개

## 사례

### [HIPS/autograd](../../analyses/HIPS__autograd.md)

- 근거: [autograd/scipy/integrate.py · grad_odeint / augmented_dynamics](https://github.com/HIPS/autograd/blob/0d32db035f6f35d10030299379259d4316644d04/autograd/scipy/integrate.py)
- 학습에 쓰는 법: 연속시간 동역학 파라미터를 학습할 때 메모리 O(1) adjoint.
- 함정: 역방향에서 y 를 다시 적분 — 강성·혼돈계에서 순방향 궤적과 어긋날 수 있음

