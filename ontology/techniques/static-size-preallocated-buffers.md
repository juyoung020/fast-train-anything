# 패널 수를 타입 파라미터로 한 MVector + LazyBufferCache 사전 할당 (`static-size-preallocated-buffers`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`, `tail-latency`
- 사용 저장소: 1개

## 사례

### [OpenSourceAWE/VortexStepMethod.jl](../../analyses/OpenSourceAWE__VortexStepMethod.jl.md)

- 근거: [src/solver.jl · Solver{P, U, T} (MVector{P,T} 버퍼, PreallocationTools.LazyBufferCache)](https://github.com/OpenSourceAWE/VortexStepMethod.jl/blob/07c49672b5aac6a45081fd52daae239080a23df3/src/solver.jl)
- 학습에 쓰는 법: 고정 크기 상태는 컴파일 상수 크기 배열로, 이중수 등 다른 원소 타입용 버퍼는 지연 캐시로.
- 함정: 패널 수 P 가 바뀌면 새 타입 → 재컴파일

