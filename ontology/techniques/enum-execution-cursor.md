# 실행 커서 필드를 참조형 Symbol 대신 값형 Enum/Int로 두어 원자 저장 장벽을 없애고 LLVM 저장 병합 유도 (`enum-execution-cursor`)

- 분류: `memory-layout`
- 병목: `instruction-throughput`, `latency-bound`
- 사용 저장소: 1개

## 사례

### [e271828e/Redstone.jl](../../analyses/e271828e__Redstone.jl.md)

- 근거: [src/executor.jl · CursorFn](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/executor.jl), [src/executor.jl · ExecutionCursor](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/executor.jl), [src/executor.jl · _clear_dispatch!](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/executor.jl)
- 학습에 쓰는 법: 예외 프레임 없이 시뮬레이션 핫루프의 오류 위치 추적이나 디버깅 상태 기록이 필요할 때 GC 비참조 정수/열거형 워드만 덮어쓴다.
- 함정: Symbol 같은 GC 참조 필드는 ARM 등에서 ordered atomic store를 유발해 인접 저장 병합 및 불필요 저장 제거를 막음

```
@enum CursorFn::Int FN_NONE FN_Y_STATE FN_Y_FEEDTHROUGH FN_X_DERIV FN_S_UPDATE FN_GUARD FN_HANDLER FN_X_PROJECTION
@inline function _clear_dispatch!(cursor::ExecutionCursor)
    cursor.comp = 0; cursor.fn = FN_NONE; nothing
end
```

