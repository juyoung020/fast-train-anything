# 하중 계수 σ를 0→1로 올리는 연속법, 수렴 실패 시 스텝 반감·이전 상태 복원, 최소 스텝에서 정지 (`load-continuation-step-halving`)

- 분류: `warm-start-continuation`
- 병목: `correctness-risk`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [luizpancini/AeroBeams.jl](../../analyses/luizpancini__AeroBeams.jl.md)

- 근거: [src/SystemSolver.jl · lss.σStep = clamp(lss.σStep/2, minLoadFacStep, ...)](https://github.com/luizpancini/AeroBeams.jl/blob/285efa818b70a610ab5d2fcfbece14340ec4bb72/src/SystemSolver.jl)
- 학습에 쓰는 법: 강한 비선형 초기조건(큰 변형·트림)을 풀 때 이전 수렴해를 초기값으로 하중을 단계적으로 올린다
- 함정: 최소 스텝에 닿으면 "Load stepping algorithm stuck" 으로 중단

