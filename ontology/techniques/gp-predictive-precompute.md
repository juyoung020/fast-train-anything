# GP 예측에 필요한 분해(Cholesky 등)를 학습 직후 한 번 precompute 하고 jit 으로 고정, 획득함수 평가 수만 번에 재사용 (`gp-predictive-precompute`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`, `recompilation`
- 사용 저장소: 1개

## 사례

### [google/vizier](../../analyses/google__vizier.md)

- 근거: [vizier/_src/algorithms/designers/gp_bandit.py · eqx.filter_jit(model.precompute_predictive)](https://github.com/google/vizier/blob/e2831ef6b072508e2943fee447198cc7dc7b57a9/vizier/_src/algorithms/designers/gp_bandit.py)
- 학습에 쓰는 법: 대리모델 예측을 반복 호출할 때 O(n³) 분해를 매번 하지 않는다(factor-apply 분리의 GP 판).

