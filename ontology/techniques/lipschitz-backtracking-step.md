# 국소 Lipschitz 추정으로 초기 γ, 하강 조건 위반 시 L×2·γ÷2 백트래킹 (`lipschitz-backtracking-step`)

- 분류: `convergence-control`
- 병목: `ill-conditioning`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [alphaville/optimization-engine](../../analyses/alphaville__optimization-engine.md)

- 근거: [rust/src/core/panoc/panoc_engine.rs · estimate_loc_lip / update_lipschitz_constant](https://github.com/alphaville/optimization-engine/blob/e243d0992ba0b091287199ed8b4d3bc9a63fcf35/rust/src/core/panoc/panoc_engine.rs), [rust/src/lipschitz_estimator.rs · LipschitzEstimator::estimate_local_lipschitz](https://github.com/alphaville/optimization-engine/blob/e243d0992ba0b091287199ed8b4d3bc9a63fcf35/rust/src/lipschitz_estimator.rs)
- 학습에 쓰는 법: 학습률을 수동 튜닝하지 않고 국소 Lipschitz 추정으로 시작하는 1차 최적화.
- 함정: 백트래킹 중 비용이 비유한이면 오류로 중단(non-finite 검사).

```
while cost_u_half_step > self.lipschitz_check_rhs()
    && it_lipschitz_search < MAX_LIPSCHITZ_UPDATE_ITERATIONS
    && self.cache.lipschitz_constant < max_lipschitz_constant()
{
    self.cache.lbfgs.reset();
    self.cache.lipschitz_constant = self.cache.lipschitz_constant * cast::<T>(2.0);
    self.cache.gamma = self.cache.gamma / cast::<T>(2.0);
```

