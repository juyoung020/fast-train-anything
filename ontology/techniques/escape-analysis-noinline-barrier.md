# 필드 저장 전용 소비자에 @noinline 입력 수집 장벽을 두어 컴파일러 탈출 분석 O(N^3) 폭발 차단 (`escape-analysis-noinline-barrier`)

- 분류: `jit-compilation`
- 병목: `developer-time`, `recompilation`
- 사용 저장소: 1개

## 사례

### [e271828e/Redstone.jl](../../analyses/e271828e__Redstone.jl.md)

- 근거: [src/store.jl · gather_input_barrier](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/store.jl), [src/executor.jl · make_bundle](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/executor.jl)
- 효과: claim: 200-wide gather 컴파일 시간 40 s 폭발 회피, 런타임 비용 ~3 ns(0 할당); source: src/store.jl; conditions: Julia 1.13 escape analysis on field-store-only consumers
- 학습에 쓰는 법: JIT/컴파일러 기반 시뮬레이터에서 넓은 상태 구조체 생성 시 컴파일 시간이 비선형으로 튈 때 함수 경계로 분석 범위를 끊어낸다.
- 함정: 인라인 해제로 약 3 ns 호출 비용이 생기므로 진짜 컴파일 폭발이 일어나는 스토어 갱신·핸들러 경로에만 선택 적용

```
@noinline gather_input_barrier(addrs, store) = gather_input(addrs, store)
```

