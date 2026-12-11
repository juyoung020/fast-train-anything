# 정수 목적의 강부등식을 ε=1 로 바꾸고 nadir+1 로 상한 (`integer-epsilon-strict-bound`)

- 분류: `problem-structure`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jump-dev/MultiObjectiveAlgorithms.jl](../../analyses/jump-dev__MultiObjectiveAlgorithms.jl.md)

- 근거: [src/algorithms/TambyVanderpooten.jl · _minimize_multiobjective!](https://github.com/jump-dev/MultiObjectiveAlgorithms.jl/blob/5a03dbf8605614efca19a9cd63b02132b06523d1/src/algorithms/TambyVanderpooten.jl)
- 학습에 쓰는 법: 이산 목표(정수 점수)를 다룰 때 구조를 이용해 수치 ε 튜닝을 없앤다.
- 함정: 정수 목적에서만 성립, 연속 목적에는 쓰면 해를 놓침

```
# Update the constraints y_i < u_i. Note that this is a strict
# equality. We use an ε of 1.0. This is also why we use yN+1 when
set = MOI.LessThan(Float64(u_i - 1))
```

