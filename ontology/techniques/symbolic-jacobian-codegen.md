# 심볼릭 해석 야코비안 + 희소 패턴을 코드로 생성(tearing 그래프에서 패턴 직접) (`symbolic-jacobian-codegen`)

- 분류: `differentiation`
- 병목: `algorithmic-complexity`, `correctness-risk`, `wallclock-eval-cost`
- 사용 저장소: 2개

다른 이름: 상태·입력 Jacobian 을 기호 미분 후 코드 생성 / 심볼릭 해석 야코비안 + 희소 패턴을 코드로 생성(tearing 그래프에서 패턴 직접)

## 사례

### [SciML/ModelingToolkit.jl](../../analyses/SciML__ModelingToolkit.jl.md)

- 근거: [src/systems/codegen.jl · MTKBase.torn_system_jacobian_sparsity](https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/src/systems/codegen.jl), [lib/ModelingToolkitBase/src/systems/codegen.jl · jacobian_sparsity / generate_jacobian (W_sparsity, jac_prototype.nzval)](https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/lib/ModelingToolkitBase/src/systems/codegen.jl), [docs/src/examples/sparse_jacobians.md · ODEProblem(sys, ...; jac = true, sparse = true)](https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/docs/src/examples/sparse_jacobians.md)
- 학습에 쓰는 법: 강성(stiff) 동역학을 암시적 적분하는 시뮬에서 유한차분 야코비안 대신 생성된 희소 해석 야코비안을 넘겨 뉴턴 반복 비용을 줄인다.
- 함정: tearing 뒤 additional_passes 로 식이 바뀌면 그래프와 식 수가 어긋나므로 패턴 계산을 포기하고 Symbolics.jacobian_sparsity 로 되돌아간다(neqs 검사)
- 함정: iip 야코비안은 jac_prototype.nzval 에 직접 쓴다 — 패턴이 W_sparsity 와 같아야 함

```
for ieq in 1:neqs
    for ivar in 𝑠neighbors(graph, ieq)
        nivar = get(var2idx, ivar, 0)
        nivar == 0 && continue
        push!(I, ieq); push!(J, nivar)
return sparse(I, J, true, neqs, neqs)
```

### [simupy/simupy](../../analyses/simupy__simupy.md)

- 근거: [simupy/systems/symbolic.py · update_state_jacobian_function / update_input_jacobian_function](https://github.com/simupy/simupy/blob/1c2c43af5d2363b8e85628a0681d2598ee00dd00/simupy/systems/symbolic.py)
- 학습에 쓰는 법: 선형화(LQR·평형점)·암시적 적분에 필요한 Jacobian 을 수치 차분 대신 생성 코드로

