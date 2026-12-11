# 이전 해를 다음 풀이 시작값으로(warmstart_backend_start_values) (`warm-start-from-previous-solution`)

- 분류: `warm-start-continuation`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [infiniteopt/InfiniteOpt.jl](../../analyses/infiniteopt__InfiniteOpt.jl.md)

- 근거: [src/backends.jl · warmstart_backend_start_values(backend::JuMPBackend)](https://github.com/infiniteopt/InfiniteOpt.jl/blob/127d68e7384cced3791371d5c44662a9b806eba8/src/backends.jl)
- 학습에 쓰는 법: 연속된 RL 스텝·에피소드에서 궤적 최적화 해를 이어 받아 반복 수를 줄인다.
- 함정: 모델을 고치기 전에 호출해야 한다(docstring 예시 'call before making model updates').

