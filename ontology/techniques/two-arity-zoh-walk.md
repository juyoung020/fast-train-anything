# 연속 내부 스테이지(0-인자)와 이산 경계(tick 인자)용 컴파일 워크를 이원화해 핫패스 분기 제거 (`two-arity-zoh-walk`)

- 분류: `divergence`
- 병목: `branch-divergence`, `instruction-throughput`
- 사용 저장소: 1개

## 사례

### [e271828e/Redstone.jl](../../analyses/e271828e__Redstone.jl.md)

- 근거: [src/executor.jl · Gated](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/executor.jl), [src/executor.jl · run_at!](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/executor.jl), [src/executor.jl · Establish](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/executor.jl)
- 학습에 쓰는 법: 다중주기 물리-제어 시뮬레이션에서 RK 내부 서브스텝이 저주파 이산 제어기 게이트 검사 자체를 건너뛰게 만든다.
- 함정: 초기화용 특수 경로에 센티널 정수를 넣으면 핫패스에 분기가 생기므로 별도 마커 타입(Establish)으로 디스패치를 분리해야 함

```
@inline run_at!(entry, store, xbuf, ẋbuf, cursor, tick) = run_entry!(entry, store, xbuf, ẋbuf, cursor)
@inline function run_at!(entry::Gated, store, xbuf, ẋbuf, cursor, tick::Int)
    (tick - entry.Φ) % entry.D == 0 && run_entry!(entry.entry, store, xbuf, ẋbuf, cursor)
    nothing
end
```

