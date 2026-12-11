# 잔차·해 변화 두 기준 동시 종료 판정 (`defect-and-change-tolerance`)

- 분류: `convergence-control`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [precise-simulation/featool-multiphysics](../../analyses/precise-simulation__featool-multiphysics.md)

- 근거: [solvestat.m · toldef 1e-6, tolchg 1e-6, reldef, relchg](https://github.com/precise-simulation/featool-multiphysics/blob/1fca801ad3c54cf7e2c90b0bf3c2e21255e4bcef/solvestat.m)
- 학습에 쓰는 법: 반복 풀이 종료를 잔차와 갱신량 둘 다로 판정해 과반복·조기종료 방지

