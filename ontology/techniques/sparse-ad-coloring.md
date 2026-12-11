# 희소성 추적(SparseConnectivityTracer) + 그래프 색칠로 야코비안·헤시안을 적은 방향 미분 수로 계산 (`sparse-ad-coloring`)

- 분류: `differentiation`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: 희소성 자동 검출 + 그리디 색칠 순방향 AD 로 야코비안/헤시안 / 희소성 추적(SparseConnectivityTracer) + 그래프 색칠로 야코비안·헤시안을 적은 방향 미분 수로 계산

## 사례

### [JuliaControl/ModelPredictiveControl.jl](../../analyses/JuliaControl__ModelPredictiveControl.jl.md)

- 근거: [src/controller/nonlinmpc.jl · DEFAULT_NONLINMPC_HESSIAN](https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/src/controller/nonlinmpc.jl)
- 학습에 쓰는 법: 다중 슈팅 궤적 최적화의 블록 희소 야코비안을 색 수만큼의 JVP 로 구한다.
- 함정: SingleShooting 은 밀집이라 기본 AutoForwardDiff, 다중 슈팅·콜로케이션에서 희소 백엔드가 이득

```
jacobian: AutoSparse (AutoForwardDiff, TracerSparsityDetector, GreedyColoringAlgorithm)
```

### [SciML/Optimization.jl](../../analyses/SciML__Optimization.jl.md)

- 근거: [lib/OptimizationBase/src/OptimizationDISparseExt.jl · generate_sparse_adtype](https://github.com/SciML/Optimization.jl/blob/cd8bddaba55893b48c13eef799ff6ae89c23fc61/lib/OptimizationBase/src/OptimizationDISparseExt.jl)
- 학습에 쓰는 법: 궤적 최적화·MPC처럼 제약 야코비안이 띠/블록 희소한 문제에서 열 수만큼이 아니라 색 수만큼만 미분을 돌린다.
- 함정: 희소성 검출+색칠 자체가 비싸므로 한 번만 하고 cons_j/vjp/jvp가 공유
- 함정: Reactant 컴파일 경로와는 같이 못 쓴다(AutoSparse{AutoReactant} 거부)

```
using SparseConnectivityTracer: TracerSparsityDetector
using SparseMatrixColorings: GreedyColoringAlgorithm
# The sparse Jacobian prep (sparsity detection + coloring) is the expensive part of this
# function, so it is built once here and shared between cons_j! and the products
```

