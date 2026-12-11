# 희소성 추적(SparseConnectivityTracer) + 그래프 색칠로 야코비안·헤시안을 적은 방향 미분 수로 계산 (`jacobian-coloring`)

- 분류: `differentiation`
- 병목: `algorithmic-complexity`, `memory-capacity`, `wallclock-eval-cost`
- 사용 저장소: 10개

다른 이름: 거리-2 그래프 색칠로 희소 야코비안을 색 수만큼의 섭동으로 계산 / 그래프 컬러링(SparseMatrixColorings)과 DifferentiationInterface로 희소 야코비안을 색채 수(O(χ)) 패스로 계산 / 드라이버 수준 전체 야코비안 희소 색칠(declare_coloring)을 기본 켬 / 무작위 섭동 Jacobian 여러 장으로 희소성 자동 탐지 → 순방향·역방향·양방향(MNCO) 색칠, 개선 5 % 미만이면 색칠 끔 / 알려진 희소 패턴에 열 그래프 색칠, 색 수만큼 JVP 로 희소 야코비안 복원 / 전체 Jacobian 희소 패턴을 그래프 색칠해 열을 묶어 동시 미분(declare_coloring) / 희소 패턴 그래프 색칠(uni/star coloring)로 독립 열을 묶어 방향 미분 횟수를 색 수로 축소, 정/역방향은 ad_weight 로 선택 / 희소 패턴만으로 열 색칠, 색 수만큼 JVP 로 야코비안 압축(패턴 고정이라 모든 평가에 재사용) / 희소성 자동 검출 + 그리디 색칠 순방향 AD 로 야코비안/헤시안 / 희소성 추적(SparseConnectivityTracer) + 그래프 색칠로 야코비안·헤시안을 적은 방향 미분 수로 계산

## 사례

### [JuliaControl/ModelPredictiveControl.jl](../../analyses/JuliaControl__ModelPredictiveControl.jl.md)

- 근거: [src/controller/nonlinmpc.jl · DEFAULT_NONLINMPC_HESSIAN](https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/src/controller/nonlinmpc.jl)
- 학습에 쓰는 법: 다중 슈팅 궤적 최적화의 블록 희소 야코비안을 색 수만큼의 JVP 로 구한다.
- 함정: SingleShooting 은 밀집이라 기본 AutoForwardDiff, 다중 슈팅·콜로케이션에서 희소 백엔드가 이득

```
jacobian: AutoSparse (AutoForwardDiff, TracerSparsityDetector, GreedyColoringAlgorithm)
```

### [OpenMDAO/Aviary](../../analyses/OpenMDAO__Aviary.md)

- 근거: [aviary/core/aviary_problem.py · AviaryProblem.add_driver (use_coloring=True 기본, driver.declare_coloring)](https://github.com/OpenMDAO/Aviary/blob/6d00a271db151abe465a7f121c61ee997e4fc350/aviary/core/aviary_problem.py)
- 학습에 쓰는 법: 설계변수·제약이 많은 최적화에서 선형 해 횟수를 색 수로 줄임

```
if use_coloring:
    driver.declare_coloring(show_summary=False)
```

### [OpenMDAO/OpenMDAO](../../analyses/OpenMDAO__OpenMDAO.md)

- 근거: [openmdao/utils/coloring.py · _DEF_COMP_SPARSITY_ARGS (num_full_jacs 3, tol 1e-25, perturb_size 1e-9, min_improve_pct 5)](https://github.com/OpenMDAO/OpenMDAO/blob/3cd7292f29081a26a671665c567658deaf98a5ed/openmdao/utils/coloring.py), [openmdao/utils/coloring.py · ColoringMeta._pct_improvement_good; bidirectional coloring (Minimum Nonzero Count Order)](https://github.com/OpenMDAO/OpenMDAO/blob/3cd7292f29081a26a671665c567658deaf98a5ed/openmdao/utils/coloring.py)
- 학습에 쓰는 법: 환경·대리모델 Jacobian(시스템 식별, 미분 가능 시뮬)의 희소성을 자동 탐지해 순방향/역방향 패스 수를 색 수로 줄인다.
- 함정: 희소성은 무작위 점 3개에서 추정한 것이라 우연한 0 을 구조적 0 으로 오인할 수 있다 — tol 스윕(orders) 옵션으로 완화.
- 함정: 이득이 작으면 색칠 오버헤드만 남으므로 최소 개선율 게이트를 둔다.

```
'num_full_jacs': 3,      # number of full jacobians to generate before computing sparsity
'perturb_size': 1e-9,    # size of input/output perturbation during generation of sparsity
'min_improve_pct': 5.,   # don't use coloring unless at least 5% decrease in number of solves
```

### [OpenMDAO/dymos](../../analyses/OpenMDAO__dymos.md)

- 근거: [benchmark/benchmark_brachistochrone.py · p.driver.declare_coloring() (simul_derivs)](https://github.com/OpenMDAO/dymos/blob/daeee14c451694fc29f0f510457e2d5eac967efc/benchmark/benchmark_brachistochrone.py)
- 학습에 쓰는 법: 희소 Jacobian 을 FD·순방향 AD 로 구할 때 색 수만큼만 평가.

### [OpenSCvx/OpenSCvx](../../analyses/OpenSCvx__OpenSCvx.md)

- 근거: [openscvx/discretization/sparse_utils/sparse_jacobian.py · color_columns / _build_coloring_data / make_sparse_jacobian_fns](https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/openscvx/discretization/sparse_utils/sparse_jacobian.py)
- 학습에 쓰는 법: 차원 큰 동역학의 야코비안(선형화 MPC, 미분 가능 시뮬)을 n 번 대신 색 수만큼의 JVP 로
- 함정: 탐욕(first-fit) 색칠이라 최소 색 수 보장 아님. 색칠은 정적(컴파일 전) 계산

```
# Instead of computing all n_x (or n_u) columns via jax.jacfwd, we use column graph
# coloring to determine the minimum number of directional derivatives (JVPs) needed
col_order = np.argsort(-pattern.sum(axis=0))
```

### [SciML/NonlinearSolve.jl](../../analyses/SciML__NonlinearSolve.jl.md)

- 근거: [lib/NonlinearSolveBase/ext/NonlinearSolveBaseSparseMatrixColoringsExt.jl · select_fastest_coloring_algorithm](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/ext/NonlinearSolveBaseSparseMatrixColoringsExt.jl), [lib/NonlinearSolveBase/src/jacobian.jl · construct_jacobian_cache](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/src/jacobian.jl)
- 학습에 쓰는 법: 격자·회로·트러스처럼 야코비안이 희소한 대규모 시뮬레이션의 암시적 풀이 및 민감도 계산을 O(N)에서 O(색채 수)로 단축한다.
- 함정: 희소 패턴(jac_prototype)이 부정확하거나 동적으로 변하면 누락된 비영 원소로 인해 뉴턴 방향이 틀어질 수 있음

```
if SciMLBase.has_colorvec(f)
    return ConstantColoringAlgorithm{ifelse(ADTypes.mode(ad) isa ADTypes.ReverseMode, :row, :column)}(prototype, f.colorvec)
end
return GreedyColoringAlgorithm(LargestFirst())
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

### [casadi/casadi](../../analyses/casadi__casadi.md)

- 근거: [casadi/core/sparsity_internal.cpp · SparsityInternal::uni_coloring, star_coloring, star_coloring2](https://github.com/casadi/casadi/blob/5bc2c4b99eb5253c74c45b10a0943359143ab867/casadi/core/sparsity_internal.cpp), [casadi/core/function_internal.cpp · ad_weight_ = 0.33, ad_weight_sp_ = 0.49](https://github.com/casadi/casadi/blob/5bc2c4b99eb5253c74c45b10a0943359143ab867/casadi/core/function_internal.cpp)
- 학습에 쓰는 법: 동역학 야코비안(암시적 적분·미분 시뮬)을 열 수가 아니라 색 수만큼의 JVP 로 구한다.

### [mdolab/dafoam](../../analyses/mdolab__dafoam.md)

- 근거: [src/adjoint/DAColoring/DAColoring.C · parallelD2Coloring](https://github.com/mdolab/dafoam/blob/0f9cd395cf822b5b2f03de26f21fbb488d1aea18/src/adjoint/DAColoring/DAColoring.C)
- 학습에 쓰는 법: 희소 야코비안이 필요한 시스템 식별·MPC 선형화는 색칠로 열 묶음을 한 번에 섭동/JVP 한다.
- 함정: 색이 10000 개를 넘으면 오류로 간주(코드 주석)

### [pybamm-team/PyBaMM](../../analyses/pybamm-team__PyBaMM.md)

- 근거: [packages/pybamm-rust/pybamm-core/src/coloring.rs · 열 색칠](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/src/coloring.rs), [packages/pybamm-rust/pybamm-core/tests/test_coloring_correctness.rs · 색칠 정확성 테스트](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/tests/test_coloring_correctness.rs)
- 학습에 쓰는 법: 암시적 적분(강성 시뮬)의 야코비안 비용을 n 에서 색 수로

```
//! Column coloring that compresses a sparse Jacobian into few JVP passes.
//! Only the pattern is consulted, so a coloring stays valid for every evaluation.
```

