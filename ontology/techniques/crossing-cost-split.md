# bench 가 함수별로 원본 ns, 이식본 단독(port_ns) (`crossing-cost-split`)

- 분류: `measurement`
- 병목: `launch-overhead`, `measurement-error`
- 사용 저장소: 1개

다른 이름: bench 가 함수별로 원본 ns, 이식본 단독(port_ns), 경계 횡단(crossing_ns)을 나눠 '느린 이식 vs 비싼 횡단'을 구분하고 판정(ship/keep/speed up/port bigger)

## 사례

### [erkamyaman/rust-anything](../../analyses/erkamyaman__rust-anything.md)

- 근거: [src/bench.rs · per_call / measure / explain_lines](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/bench.rs), [src/harness.rs · BenchRow.port_ns / crossing_ns](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/harness.rs)
- 학습에 쓰는 법: 커널 시간과 호스트↔장치 동기화·런치 비용을 따로 재서 '커널을 더 빠르게'인지 '더 크게 묶기'인지 정한다
- 함정: min_ms(기본 200ms) 동안 반복해 호출당 시간을 냄
- 함정: load average 로 바쁜 기계면 경고, Node 버전이 engines 와 다르면 경고

```
let with = per_call(cases, min, &call);
let without = per_call(cases, min, &copy);
... "ns": (with - without).max(0.0)
```

