# 진동·이동 감지로 탐색 범위 순차 축소(SDR) (`sequential-domain-reduction`)

- 분류: `convergence-control`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [bayesian-optimization/BayesianOptimization](../../analyses/bayesian-optimization__BayesianOptimization.md)

- 근거: [bayes_opt/domain_reduction.py · SequentialDomainReductionTransformer (gamma_osc=0.7, gamma_pan=1.0, eta=0.9, minimum_window)](https://github.com/bayesian-optimization/BayesianOptimization/blob/ec451235ec4c4c8782d7d10a83a59311c1937aa9/bayes_opt/domain_reduction.py)
- 학습에 쓰는 법: 시뮬 기반 튜닝 후반에 최적점 주변으로 범위를 좁혀 남은 예산을 집중.
- 함정: 너무 빨리 줄이면 전역 최적을 잘라냄 — minimum_window 로 하한

```
self.gamma = 0.5 * (self.gamma_pan * (1.0 + self.c_hat) + self.gamma_osc * (1.0 - self.c_hat))
self.contraction_rate = self.eta + np.abs(self.current_d) * (self.gamma - self.eta)
self.r = self.contraction_rate * self.r
```

