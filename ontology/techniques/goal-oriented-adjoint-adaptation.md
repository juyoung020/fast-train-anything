# 수반(adjoint) 기반 목표 지향 메시 적응(관심 출력 오차에 기여하는 곳만 세분화) (`goal-oriented-adjoint-adaptation`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [nasa/pyrefine](../../analyses/nasa__pyrefine.md)

- 근거: [pyrefine/refine/goal_oriented.py · RefineGoalOriented](https://github.com/nasa/pyrefine/blob/ce7e404b311c0a85fe68fa0bc2c183906f500492/pyrefine/refine/goal_oriented.py), [pyrefine/simulation/fun3d_adjoint.py · SimulationFun3dSFEAdjoint](https://github.com/nasa/pyrefine/blob/ce7e404b311c0a85fe68fa0bc2c183906f500492/pyrefine/simulation/fun3d_adjoint.py)
- 학습에 쓰는 법: 학습 목적(보상·손실)에 민감한 영역에만 계산을 배분한다는 원칙.
- 함정: 순방향+수반 해석을 모두 돌려야 해 단계당 비용 증가

