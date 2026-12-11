# Picard 몇 번 후 Newton 으로 전환 + 완화 계수 스케줄 (`picard-then-newton`)

- 분류: `warm-start-continuation`
- 병목: `ill-conditioning`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [precise-simulation/featool-multiphysics](../../analyses/precise-simulation__featool-multiphysics.md)

- 근거: [solvestat.m · nsolve <0 - |nsolve|-Picard steps before Newton; nlrlx 0.5*(1+(it>5))](https://github.com/precise-simulation/featool-multiphysics/blob/1fca801ad3c54cf7e2c90b0bf3c2e21255e4bcef/solvestat.m)
- 학습에 쓰는 법: 내부 비선형 풀이(암시적 적분·접촉)에서 견고한 고정점 반복으로 수렴 영역에 들어간 뒤 Newton 으로 빠르게 수렴
- 함정: Jacobian 기본값(jac=0)은 수치 미분 — 비쌈, 기호 Jacobian 구조체 제공 시 직접 조립

