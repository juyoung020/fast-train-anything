# 차원과 무관하게 초구 위 무작위 방향 1개로 경사를 추정(평가 2회) (`spsa-single-perturbation-gradient`)

- 분류: `gradient-free`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [idaholab/raven](../../analyses/idaholab__raven.md)

- 근거: [ravenframework/Optimizers/gradients/SPSA.py · SPSA.chooseEvaluationPoints](https://github.com/idaholab/raven/blob/804e722fac09b51c475a70884aad38560f40675f/ravenframework/Optimizers/gradients/SPSA.py)
- 학습에 쓰는 법: 평가가 비싼 고차원 하이퍼파라미터·보상 계수 튜닝에서 유한차분(2N 회) 대신 2 회 평가로 방향을 얻는다.
- 함정: 잡음이 크므로 적응형 스텝·지속성 수렴 판정과 함께 써야 함

```
perturb = np.atleast_1d(randomUtils.randPointsOnHypersphere(self.N))
```

