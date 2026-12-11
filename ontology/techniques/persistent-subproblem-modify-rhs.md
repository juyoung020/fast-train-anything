# 부분문제 제약을 한 번만 추가하고 우변만 바꿔 재사용 (`persistent-subproblem-modify-rhs`)

- 분류: `warm-start-continuation`
- 병목: `iteration-count`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jump-dev/MultiObjectiveAlgorithms.jl](../../analyses/jump-dev__MultiObjectiveAlgorithms.jl.md)

- 근거: [src/algorithms/TambyVanderpooten.jl · _minimize_multiobjective!](https://github.com/jump-dev/MultiObjectiveAlgorithms.jl/blob/5a03dbf8605614efca19a9cd63b02132b06523d1/src/algorithms/TambyVanderpooten.jl)
- 학습에 쓰는 법: 반복적으로 비슷한 최적화(예: MPC·HPO 내부 문제)를 풀 때 모델을 다시 만들지 말고 파라미터(우변)만 바꿔 솔버 내부 상태를 유지한다.
- 함정: 끝에 MOI.delete.(model, ε_constraints) 로 원상복구해야 모델 재사용 가능

```
# Instead of adding and deleting constraints during the algorithm, we add
# them all here at the beginning.
ε_constraints = [MOI.Utilities.normalize_and_add_constraint(inner, f_i, MOI.LessThan(yN[i] + obj_constants[i])) ...]
...
MOI.set(inner, MOI.ConstraintSet(), ε_constraints[i], set)
```

