# EI-Greedy/DEIM 보간점에서만 비선형 연산자를 제한 평가 (`empirical-interpolation-restricted-op`)

- 분류: `model-reduction`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pymor/pymor](../../analyses/pymor__pymor.md)

- 근거: [src/pymor/algorithms/ei.py · ei_greedy](https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/algorithms/ei.py), [src/pymor/algorithms/ei.py · deim](https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/algorithms/ei.py), [src/pymor/operators/ei.py · EmpiricalInterpolatedOperator.apply](https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/operators/ei.py)
- 학습에 쓰는 법: 비선형 물리 항(공력·접촉)을 소수 샘플 점에서만 평가하는 대리 환경을 만든다.
- 함정: 연산자에 restricted 가 없으면 경고 후 전체 연산자 평가(속도 이득 없음)
- 함정: 보간 DOF 중복 선택 시 중단(new_dof in interpolation_dofs)

```
self.restricted_operator, self.source_dofs = operator.restricted(interpolation_dofs)
...
U_dofs = NumpyVectorSpace.make_array(U.dofs(self.source_dofs))
AU = self.restricted_operator.apply(U_dofs, mu=mu)
```

