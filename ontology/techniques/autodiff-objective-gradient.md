# 추정기 분산을 torch autograd 로 미분해 SLSQP 에 jac 제공 (`autodiff-objective-gradient`)

- 분류: `differentiation`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [nasa/MXMCPy](../../analyses/nasa__MXMCPy.md)

- 근거: [mxmc/optimizers/approximate_control_variates/acv_optimizer.py · ACVOptimizer._compute_objective_function (variance.backward())](https://github.com/nasa/MXMCPy/blob/5b5d0d74106f8701d951d00aa64a8b06d0dc8666/mxmc/optimizers/approximate_control_variates/acv_optimizer.py)
- 학습에 쓰는 법: 작은 설계 최적화 문제도 목적함수를 autograd 텐서로 쓰면 유한차분 없이 정확한 기울기를 준다.
- 함정: 제약 위반 시 9e99·|r|^2 벌점으로 대체

