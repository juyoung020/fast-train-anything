# 적분기 스크래치와 모델 실행기를 스칼라 타입 T로 제네릭화해 ForwardDiff.Dual로 정확 야코비안·선형화 계산 (`type-generic-ad-friendly-rhs`)

- 분류: `differentiation`
- 병목: `developer-time`, `numerical-drift`, `wallclock-eval-cost`
- 사용 저장소: 2개

다른 이름: 상태·파라미터 타입을 제네릭(TF)으로 두어 ForwardDiff/ReverseDiff 듀얼 수가 그대로 흐르게 / 적분기 스크래치와 모델 실행기를 스칼라 타입 T로 제네릭화해 ForwardDiff.Dual로 정확 야코비안·선형화 계산

## 사례

### [byuflowlab/SixDOF.jl](../../analyses/byuflowlab__SixDOF.jl.md)

- 근거: [src/SixDOF.jl · State](https://github.com/byuflowlab/SixDOF.jl/blob/5f66d3bd7564add9e7cfb4516864e724d442f3df/src/SixDOF.jl), [test/testderiv.jl · wrapper](https://github.com/byuflowlab/SixDOF.jl/blob/5f66d3bd7564add9e7cfb4516864e724d442f3df/test/testderiv.jl)
- 학습에 쓰는 법: 동역학 우변을 타입 제네릭으로 작성하면 같은 코드로 선형화·시스템 식별·미분 가능 시뮬 학습에 기울기를 얻는다.
- 함정: 출력 버퍼를 eltype(x)로 만들어야 듀얼 수를 담을 수 있음

```
struct State{TF}
ds = zeros(eltype(x[1]), 12)
sixdof!(ds, s0, params, time)
```

### [e271828e/Redstone.jl](../../analyses/e271828e__Redstone.jl.md)

- 근거: [src/stepper.jl · RK4Stepper](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/stepper.jl), [src/linearize.jl · Taps](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/linearize.jl)
- 효과: claim: sin(50x)+x^3 기준 수치 야코비안 오차 4e-5 대비 정확 미분 오차 0; source: design/reports/20261210_pathsim_comparison/report.md; conditions: Dual scratch half + frozen discrete cells
- 학습에 쓰는 법: 이산 상태를 동결한 채 연속 상태·입력만 Dual로 시딩해 트림, LQR 선형화, 미분 가능 제어 학습에 정확한 기울기를 공급한다.
- 함정: 셀 키 생성 시 모듈 컨텍스트 없는 완전 수식 타입 문자열을 써야 외부 태깅된 Dual 타입이 생성 함수에서 불일치하지 않음

```
struct RK4Stepper{T} <: AbstractStepper
    x₀::Vector{T}; k₁::Vector{T}; k₂::Vector{T}; k₃::Vector{T}; k₄::Vector{T}
end
```

