# 다물체 구속조건 야코비안을 JAX jacfwd/jacrev 로 자동 생성 (`ad-constraint-jacobians`)

- 분류: `differentiation`
- 병목: `correctness-risk`, `developer-time`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [ImperialCollegeLondon/sharpy](../../analyses/ImperialCollegeLondon__sharpy.md)

- 근거: [sharpy/structure/utils/lagrangeconstraintsjax.py · Constraint.__init__ (jacobian_method forward/reverse)](https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/structure/utils/lagrangeconstraintsjax.py), [sharpy/solvers/nonlineardynamicmultibodyjax.py · NonLinearDynamicMultibodyJAX](https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/solvers/nonlineardynamicmultibodyjax.py)
- 학습에 쓰는 법: 손으로 유도하던 구속 야코비안을 AD 로 바꿔 새 구속 추가 시 개발 시간·오류를 줄인다.
- 함정: 주석: 현재 forward 만 동작하는 것으로 보임. 최종 선형계는 np.linalg.solve(dense)

```
match data.settings['jacobian_method']:
    case 'forward': self.jac_func = jax.jacfwd
    case 'reverse': self.jac_func = jax.jacrev
```

