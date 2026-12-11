# infiniteopt/InfiniteOpt.jl (relevance: partial)

## 개요
JuMP 위에서 무한 차원 최적화(시간, 공간, 불확실성 파라미터에 걸친 변수와 제약)를 모델링한다. 지지점 기반 전사(`src/TranscriptionOpt`)로 유한 NLP로 바꾸고, 적분과 기댓값은 `MeasureToolbox`에서 구적법으로 전개한다. 속도 수치는 없다.

## 기법
1. **지속 백엔드 + 파라미터 갱신**: 파라미터와 파라미터 함수를 `MOI.Parameter` 변수로 만든다(`transcribe.jl::transcribe_parameter_functions!`). 재풀이 때는 `set_parameter_value`만 바꾸고 모델과 솔버는 다시 만들지 않는다. 갱신이 필요 없으면 `update_parameter_functions=false`로 상수를 박아 모델을 줄인다.
2. **이전 해로 웜스타트** (`backends.jl::warmstart_backend_start_values`): 모델을 고치기 전에 호출해야 한다.
3. **ExaModels / MadNLPGPU**: 같은 식이 지지점마다 반복되는 구조를 ExaModels로 넘겨 모델 생성과 AD 시간을 줄이고, CUDA GPU에서 푼다(`docs/src/tutorials/resolves.md`).
4. **전사 시 사전 할당**: `sizehint!`, `undef` 배열, `@inbounds`.

## 학습에 쓰는 법
- 학습 루프 안의 MPC나 궤적 최적화는 한 번만 빌드한다. 초기상태와 목표는 파라미터로 두고, 이전 해로 웜스타트한다.
- 이산화 반복 구조가 있으면 구조를 아는 모델러(ExaModels류)로 AD 비용을 줄인다.

## 출처
- https://github.com/infiniteopt/InfiniteOpt.jl/blob/127d68e7384cced3791371d5c44662a9b806eba8/src/TranscriptionOpt/transcribe.jl
- https://github.com/infiniteopt/InfiniteOpt.jl/blob/127d68e7384cced3791371d5c44662a9b806eba8/src/backends.jl
- https://github.com/infiniteopt/InfiniteOpt.jl/blob/127d68e7384cced3791371d5c44662a9b806eba8/docs/src/tutorials/resolves.md
