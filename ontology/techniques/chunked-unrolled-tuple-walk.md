# 스케줄 엔트리를 참조 보유 청크 튜플 + @noinline 장벽 + @generated 전개로 순회 (`chunked-unrolled-tuple-walk`)

- 분류: `jit-compilation`
- 병목: `launch-overhead`, `memory-bandwidth`, `recompilation`
- 사용 저장소: 1개

## 사례

### [e271828e/Redstone.jl](../../analyses/e271828e__Redstone.jl.md)

- 근거: [src/executor.jl · Chunk](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/executor.jl), [src/executor.jl · _walk](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/executor.jl), [src/store.jl · _unrolled](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/store.jl)
- 효과: claim: 100개 피드백 루프(300 컴포넌트) 1.6 us/step, 0 바이트 할당, 120 청크에서도 추론 유지; source: design/reports/20261210_pathsim_comparison/report.md; conditions: Apple M4, Julia 1.13.4, RK4
- 학습에 쓰는 법: 다수 이종 모듈(센서·제어기·플랜트)을 연결한 시뮬레이터에서 동적 디스패치와 거대 단일 함수 컴파일 폭발을 동시에 피한다.
- 함정: Base.tail 재귀는 32개 초과 튜플에서 추론이 깨져 매 호출 힙 할당을 유발하므로 @generated 일괄 전개가 필수
- 함정: Chunk를 불변 구조체로 두면 @noinline 호출마다 인라인 복사되므로 mutable struct로 포인터 1개만 전달해야 함

```
mutable struct Chunk{E<:Tuple,S,X}
    entries::E; store::S; xbuf::X; ẋbuf::X; cursor::ExecutionCursor
end
@noinline (chunk::Chunk)() = _walk(chunk.entries, chunk.store, chunk.xbuf, chunk.ẋbuf, chunk.cursor)
_unrolled(statement, n::Int) = Expr(:block, Expr(:meta, :inline), map(statement, 1:n)..., :nothing)
```

