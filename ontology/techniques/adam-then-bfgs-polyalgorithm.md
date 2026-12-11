# 결정론적 손실이면 Adam으로 거칠게 → BFGS로 마무리하는 폴리알고리즘 (`adam-then-bfgs-polyalgorithm`)

- 분류: `gradient-based`
- 병목: `ill-conditioning`, `iteration-count`
- 사용 저장소: 2개

다른 이름: Adam 으로 거칠게 → L-BFGS 로 마무리 / 결정론적 손실이면 Adam으로 거칠게 → BFGS로 마무리하는 폴리알고리즘

## 사례

### [SciML/Optimization.jl](../../analyses/SciML__Optimization.jl.md)

- 근거: [lib/OptimizationPolyalgorithms/src/OptimizationPolyalgorithms.jl · PolyOpt](https://github.com/SciML/Optimization.jl/blob/cd8bddaba55893b48c13eef799ff6ae89c23fc61/lib/OptimizationPolyalgorithms/src/OptimizationPolyalgorithms.jl)
- 학습에 쓰는 법: PINN·시스템 식별·신경 ODE 학습에서 Adam 300 스텝 후 BFGS로 전환해 마지막 수렴을 빠르게.
- 함정: 손실을 두 번 평가해 같은지로 결정성 판정, 미니배치·확률적 손실이면 maxiters 필수

```
deterministic = first(loss(θ)) == first(loss(θ))
res1 = OptimizationBase.solve(prob, Optimisers.Adam(0.01), args...; maxiters = 300)
optprob2 = remake(prob, u0 = res1.u)
res1 = OptimizationBase.solve(optprob2, Optim.BFGS(initial_stepnorm = 0.01), ...)
```

### [lululxvi/deepxde](../../analyses/lululxvi__deepxde.md)

- 근거: [deepxde/model.py · compile(lr ... For L-BFGS ...)](https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/model.py), [deepxde/optimizers/tensorflow/tfp_optimizer.py · lbfgs_minimize](https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/optimizers/tensorflow/tfp_optimizer.py)
- 학습에 쓰는 법: 결정론적 손실(시스템 식별·대리모델 적합)은 1차 최적화 후 준뉴턴으로 수렴을 가속.
- 함정: L-BFGS 는 전체 배치(고정 콜로케이션) 전제 — 미니배치 잡음에 약함

