# 수정 뉴턴(JacobianReuse)으로 잔차 감소율·수명·크기 임계값에 따라 야코비안과 LU 분해를 적응 재사용 (`jacobian-reuse-heuristic`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`, `iteration-count`, `wallclock-eval-cost`
- 사용 저장소: 4개

다른 이름: Jacobian·W 행렬 재계산을 γdt 변화율·수렴 실패·나이로만 결정 / 선형계 설정(야코비안·전처리)을 최대 20 스텝마다 또는 gamma 변화가 클 때만 재계산 / 수렴률(이전/현재 잔차)이 임계 이상이면 구조·공력 야코비안 갱신을 따로 생략하는 Newton chord / 수정 뉴턴(JacobianReuse)으로 잔차 감소율·수명·크기 임계값에 따라 야코비안과 LU 분해를 적응 재사용

## 사례

### [SciML/NonlinearSolve.jl](../../analyses/SciML__NonlinearSolve.jl.md)

- 근거: [lib/NonlinearSolveFirstOrder/src/jacobian_reuse.jl · JacobianReuse](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveFirstOrder/src/jacobian_reuse.jl), [lib/NonlinearSolveFirstOrder/src/jacobian_reuse.jl · JACOBIAN_REUSE_SIZE_CUTOFF](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveFirstOrder/src/jacobian_reuse.jl)
- 학습에 쓰는 법: 암시적 물리 적분기·DAE 초기화·비선형 MPC의 뉴턴 반복에서 수렴 근방의 야코비안 평가와 LU 분해 비용을 대폭 절감한다.
- 함정: 상태가 변하는 StatefulJacobianOperator나 비선형성이 강한 구간에서는 재사용 시 수렴이 저하되므로 max_residual_ratio 초과 또는 max_age 도달 시 즉시 재계산해야 함
- 함정: 차원 16 미만의 소형 시스템에서는 LU 재분해 비용이 작아 재사용 이득보다 수렴 반복 증가 손실이 크므로 크기 임계값(JACOBIAN_REUSE_SIZE_CUTOFF = 16)이 필요함

```
const JACOBIAN_REUSE_SIZE_CUTOFF = 16
# Concrete policy type so runtime size check stays type-stable;
# max_age = 10, max_residual_ratio = 0.1; disables on StatefulJacobianOperator
```

### [SciML/OrdinaryDiffEq.jl](../../analyses/SciML__OrdinaryDiffEq.jl.md)

- 근거: [lib/OrdinaryDiffEqDifferentiation/src/derivative_utils.jl · do_newJW, _rosenbrock_jac_reuse_decision_alg](https://github.com/SciML/OrdinaryDiffEq.jl/blob/fff26e8ae9f8e659f7bd40fe3898d585eac84afb/lib/OrdinaryDiffEqDifferentiation/src/derivative_utils.jl)
- 학습에 쓰는 법: 음해 적분 시뮬에서 매 스텝 Jacobian 분해를 피하고 dt 변화가 클 때만 재분해
- 함정: 선형 계는 J 불변이라 W만 O(n²) 재이동, 비적응 모드는 매 스텝 재분해
- 함정: DAE는 dF/du, dF/d(du) 분리로 cj 바뀌어도 J 재계산 없이 W만

```
smallstepchange = abs(iγdt / W_iγdt - 1) <= get_new_W_γdt_cutoff(nlsolver)
jbad = nlsolver.status === TryAgain && smallstepchange
wbad = (!smallstepchange) || (isfs && errorfail) || nlsolver.status === Divergence
# Rosenbrock: |dtgamma/last_dtgamma - 1| > jac_reuse_gamma_tol(0.03) 또는 max_jac_age 초과 시 재계산
```

### [llnl/sundials](../../analyses/llnl__sundials.md)

- 근거: [src/cvode/cvode_impl.h · MSBP_DEFAULT 20 (max steps between lsetup calls), DGMAX_LSETUP_DEFAULT](https://github.com/llnl/sundials/blob/312fc0f3684f27209ca9dc9249d194436eb41a7a/src/cvode/cvode_impl.h), [src/cvode/cvode_ls.c · msbj = CVLS_MSBJ, dgmax_jbad, CVodeSetJacEvalFrequency](https://github.com/llnl/sundials/blob/312fc0f3684f27209ca9dc9249d194436eb41a7a/src/cvode/cvode_ls.c)
- 학습에 쓰는 법: 암시적 적분 환경에서 야코비안·분해를 여러 스텝 재사용해 스텝 비용을 줄인다.
- 함정: 강성 변화가 빠르면 오래된 야코비안으로 뉴턴 수렴 실패 → 재설정

### [luizpancini/AeroBeams.jl](../../analyses/luizpancini__AeroBeams.jl.md)

- 근거: [src/SystemSolver.jl · skipJacobianUpdate / skipAeroJacobianUpdate (minConvRateJacUpdate)](https://github.com/luizpancini/AeroBeams.jl/blob/285efa818b70a610ab5d2fcfbece14340ec4bb72/src/SystemSolver.jl)
- 학습에 쓰는 법: 스텝 안 뉴턴 풀이에서 비싼 야코비안(특히 공력 미분)을 수렴이 잘 될 때 재사용해 스텝 비용을 줄인다
- 함정: 수렴이 느려지면 다시 갱신하도록 임계값(>1) 설계 필요

```
s.convRate = s.ϵ_abs_previous / s.ϵ_abs
if method == :NewtonChord && s.iter > 1
    s.skipJacobianUpdate = s.convRate > minConvRateJacUpdate
    s.skipAeroJacobianUpdate = s.convRate > minConvRateAeroJacUpdate
```

