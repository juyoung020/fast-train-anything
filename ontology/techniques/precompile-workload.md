# 비강성(Tsit5)·강성(Rodas5P, Robertson) 대표 풀이를 사전 컴파일 (`precompile-workload`)

- 분류: `jit-compilation`
- 병목: `developer-time`, `measurement-error`, `recompilation`
- 사용 저장소: 9개

다른 이름: PrecompileTools 로 bode/step/feedback/minreal 등 대표 호출 사전 컴파일 / PrecompileTools 로 대표 워크로드를 미리 컴파일해 첫 호출 지연(TTFX) 감소 / PrecompileTools 작업 부하로 첫 호출 지연(TTFX) 감소 / PrecompileTools 작업부하 + eval_expression 으로 생성 함수까지 사전 컴파일 / PrecompileTools 작업부하로 첫 호출 지연 단축 / PrecompileTools 작업부하로 첫 호출 컴파일 지연 줄이기 / max-autotune 컴파일 모델을 실행 간 재사용, 첫 실행은 가짜 라벨로 컴파일 워밍업 / 대표 폐루프 시뮬레이션·트림·선형화 워크로드를 PrecompileTools로 패키지 이미지에 사전 컴파일 / 비강성(Tsit5)·강성(Rodas5P, Robertson) 대표 풀이를 사전 컴파일

## 사례

### [JuliaControl/ControlSystems.jl](../../analyses/JuliaControl__ControlSystems.jl.md)

- 근거: [lib/ControlSystemsBase/src/precompilation.jl · @compile_workload](https://github.com/JuliaControl/ControlSystems.jl/blob/ed87b31bf2e7cccdf66f6ba2054e574ccc0405a8/lib/ControlSystemsBase/src/precompilation.jl)
- 학습에 쓰는 법: 첫 호출 컴파일 지연 제거.

### [JuliaControl/ModelPredictiveControl.jl](../../analyses/JuliaControl__ModelPredictiveControl.jl.md)

- 근거: [src/precompile.jl · @compile_workload](https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/src/precompile.jl)
- 학습에 쓰는 법: Julia 기반 학습 도구는 대표 호출을 사전 컴파일해 첫 스텝 JIT 대기를 없앤다.

### [KellerJordan/cifar10-airbench](../../analyses/KellerJordan__cifar10-airbench.md)

- 근거: [airbench94_muon.py · __main__ (main('warmup', model))](https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench94_muon.py)
- 학습에 쓰는 법: 반복 실험(시드 스윕·HPO)에서 컴파일은 한 번만.
- 함정: warmup 실행은 무작위 라벨 — 데이터 무관 컴파일 시간만 소모

```
model.compile(mode="max-autotune")
main("warmup", model)
accs = torch.tensor([main(run, model) for run in range(200)])
```

### [OpenSourceAWE/VortexStepMethod.jl](../../analyses/OpenSourceAWE__VortexStepMethod.jl.md)

- 근거: [src/precompile.jl · @setup_workload / @compile_workload](https://github.com/OpenSourceAWE/VortexStepMethod.jl/blob/07c49672b5aac6a45081fd52daae239080a23df3/src/precompile.jl)
- 학습에 쓰는 법: Julia/JAX 환경은 대표 입력으로 미리 컴파일해 학습 시작 지연을 없앤다.
- 함정: 주석 - segfault 회피로 최소 작업만 사전 컴파일

### [SciML/DifferentialEquations.jl](../../analyses/SciML__DifferentialEquations.jl.md)

- 근거: [src/DifferentialEquations.jl · @setup_workload / @compile_workload](https://github.com/SciML/DifferentialEquations.jl/blob/315408726434ae798ed778f76f15b143adccbda5/src/DifferentialEquations.jl)
- 학습에 쓰는 법: Julia 기반 시뮬 환경은 대표 강성/비강성 풀이를 사전 컴파일해 학습 시작 지연을 줄인다.
- 함정: 사용자 우변 함수 타입마다 특수화는 여전히 첫 호출 때 발생

```
@compile_workload begin
    solve(scalar_problem, Tsit5())
    solve(stiff_problem, Rodas5P())
end
```

### [SciML/FiniteVolumeMethod1D.jl](../../analyses/SciML__FiniteVolumeMethod1D.jl.md)

- 근거: [src/precompilation.jl · @setup_workload / @compile_workload](https://github.com/SciML/FiniteVolumeMethod1D.jl/blob/a6e46229a6f9263e4bb2fe26836c2d5106d45ec3/src/precompilation.jl)
- 학습에 쓰는 법: JIT 언어(Julia·JAX)로 쓴 환경은 대표 입력으로 미리 컴파일/캐시해 학습 시작 지연을 줄인다.
- 함정: 사용자 클로저 타입은 매번 달라 해당 부분은 여전히 첫 호출에 컴파일

```
@compile_workload begin
    geom = FVMGeometry(mesh_points)
    bc_dir = BoundaryConditions(lhs = lhs_dir, rhs = rhs_dir)
    prob = FVMProblem(mesh_points, lhs_dir, rhs_dir; ...)
```

### [SciML/ModelingToolkit.jl](../../analyses/SciML__ModelingToolkit.jl.md)

- 근거: [src/precompile.jl · @compile_workload](https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/src/precompile.jl), [docs/src/basics/Precompilation.md · eval_expression = true, eval_module = @__MODULE__](https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/docs/src/basics/Precompilation.md)
- 학습에 쓰는 법: 학습 스크립트 시작마다 수십 초 걸리는 첫 호출 컴파일(TTFX)을 패키지 사전 컴파일로 옮겨 실험 반복 주기를 줄인다.
- 함정: 기본값은 RuntimeGeneratedFunctions 로 world-age 문제를 피하지만 패키지 이미지에 캐시되지 않는다. 사전 컴파일하려면 eval_expression=true 로 모듈에 eval 해야 함

```
prob = ODEProblem(mtkcompile(sys), [x => 30.0], (0, 100), [],
    eval_expression = true, eval_module = @__MODULE__)
```

### [SciML/Optimization.jl](../../analyses/SciML__Optimization.jl.md)

- 근거: [lib/OptimizationBase/src/precompilation.jl · @compile_workload](https://github.com/SciML/Optimization.jl/blob/cd8bddaba55893b48c13eef799ff6ae89c23fc61/lib/OptimizationBase/src/precompilation.jl)
- 학습에 쓰는 법: JIT 언어 학습 코드에서 대표 작업을 패키지 사전 컴파일에 넣어 매 실행 시작 지연을 줄인다.

### [e271828e/Redstone.jl](../../analyses/e271828e__Redstone.jl.md)

- 근거: [src/precompile.jl · workload](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/precompile.jl), [src/precompile.jl · workload_loop](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/precompile.jl)
- 효과: claim: 신규 프로세스 첫 결과 시간 1.5 s; source: design/reports/20261210_pathsim_comparison/report.md; conditions: Apple M4, Julia 1.13.4
- 학습에 쓰는 법: JIT 기반 시뮬레이터의 반복 실험·워커 기동 지연(TTFX)을 줄이기 위해 핵심 적분기·트림·선형화 경로를 패키지 빌드 시점에 캐싱한다.
- 함정: 사용자 정의 컴포넌트 타입과 Dual 활성화 경로는 워크로드에 없으므로 첫 사용 시 여전히 컴파일 비용 발생

```
@setup_workload begin
    @compile_workload begin
        workload()
    end
end
```

