# Jacobian·W 행렬 재계산을 γdt 변화율·수렴 실패·나이로만 결정 (`jacobian-reuse-heuristic`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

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

