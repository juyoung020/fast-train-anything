# 재풀이 시 모델·솔버를 재구성하지 않고 MOI.Parameter 값만 갱신(지속 백엔드) (`persistent-backend-parameter-update`)

- 분류: `warm-start-continuation`
- 병목: `recompilation`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [infiniteopt/InfiniteOpt.jl](../../analyses/infiniteopt__InfiniteOpt.jl.md)

- 근거: [src/TranscriptionOpt/transcribe.jl · transcribe_parameter_functions! (set = MOI.Parameter(p_value), update_parameter_functions)](https://github.com/infiniteopt/InfiniteOpt.jl/blob/127d68e7384cced3791371d5c44662a9b806eba8/src/TranscriptionOpt/transcribe.jl), [docs/src/tutorials/resolves.md · Re-solve Tutorial (set_parameter_value)](https://github.com/infiniteopt/InfiniteOpt.jl/blob/127d68e7384cced3791371d5c44662a9b806eba8/docs/src/tutorials/resolves.md)
- 학습에 쓰는 법: 학습 중 반복 호출하는 MPC·궤적 최적화는 초기상태·목표를 파라미터로 두고 모델을 한 번만 만든다(빌드 비용 제거).
- 함정: update_parameter_functions=false 면 파라미터 함수가 상수로 박혀 재풀이 때 바꿀 수 없다(대신 모델이 작다).

```
val_type = data.update_parameter_functions ? JuMP.VariableRef : Float64
if data.update_parameter_functions
    jump_pref = JuMP.@variable(backend.model, base_name = p_name, set = MOI.Parameter(p_value))
else
    jump_pref = p_value      # 갱신 안 할 거면 상수로 박아 변수 수를 줄임
end
```

