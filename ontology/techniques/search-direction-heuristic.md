# 운전 조건(Vx, Vy 부호)에 따라 사분면 탐색 순서·괄호 탐색 방향을 바꿔 첫 사분면에서 근을 찾게 함 (`search-direction-heuristic`)

- 분류: `warm-start-continuation`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [byuflowlab/CCBlade.jl](../../analyses/byuflowlab__CCBlade.jl.md)

- 근거: [src/CCBlade.jl · solve (order, startfrom90, backwardsearch) — check to see if it would be faster to reverse the bracket search direction](https://github.com/byuflowlab/CCBlade.jl/blob/2a3838d10703d805d5b864de95165a57a09b6bbb/src/CCBlade.jl)
- 학습에 쓰는 법: 근찾기 탐색 구간·방향을 물리 조건으로 미리 좁히면 평가 횟수가 준다

