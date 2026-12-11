# 문제 유형(목적 수, 이산/연속)별 알고리즘 적용표 (`problem-class-algorithm-dispatch`)

- 분류: `algo-selection`
- 병목: `algorithmic-complexity`, `developer-time`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: 기본 알고리즘 자동 선택(solve(prob) without alg) 과 강성 여부별 솔버 / 문제 유형(목적 수, 이산/연속)별 알고리즘 적용표

## 사례

### [SciML/DifferentialEquations.jl](../../analyses/SciML__DifferentialEquations.jl.md)

- 근거: [benchmark/benchmarks.jl · SUITE["ode"]["default_alg"]](https://github.com/SciML/DifferentialEquations.jl/blob/315408726434ae798ed778f76f15b143adccbda5/benchmark/benchmarks.jl)
- 학습에 쓰는 법: 적분기 선택을 문제 특성(강성)에 맞추고 자동 선택의 비용을 명시 선택과 함께 측정한다.
- 함정: 기본 선택기 오버헤드를 명시 알고리즘과 나란히 벤치해 비교

```
SUITE["ode"]["tsit5"] = @benchmarkable solve($ode_prob, Tsit5())
SUITE["ode"]["default_alg"] = @benchmarkable solve($ode_prob)
```

### [jump-dev/MultiObjectiveAlgorithms.jl](../../analyses/jump-dev__MultiObjectiveAlgorithms.jl.md)

- 근거: [README.md · ## Algorithm 표](https://github.com/jump-dev/MultiObjectiveAlgorithms.jl/blob/5a03dbf8605614efca19a9cd63b02132b06523d1/README.md)
- 효과: claim: 2목적에서 Dichotomy 는 부분문제 68.9회로 지지해만, ε-constraint/TV 는 813~818회로 전체 전선; source: papers/Dowson_et_al_2026/final_results.out; conditions: MOKP n=200
- 학습에 쓰는 법: 다목적 튜닝에서 필요한 해 집합(지지해/전체)에 맞춰 가중합 vs ε-제약을 고른다.
- 함정: Dichotomy 는 지지(supported) 해만 찾음 — 빠르지만 전선 일부

