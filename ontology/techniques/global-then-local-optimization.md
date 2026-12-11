# 전역(DIRECT-L) 탐색 후 국소(BOBYQA) 다듬기 (`global-then-local-optimization`)

- 분류: `gradient-free`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [e271828e/Flight.jl](../../analyses/e271828e__Flight.jl.md)

- 근거: [lib/FlightApps/design/pidopt.jl · optimize_PID](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightApps/design/pidopt.jl), [lib/FlightApps/src/c172/c172.jl · trim (Opt(:LN_BOBYQA))](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightApps/src/c172/c172.jl)
- 학습에 쓰는 법: 주파수 영역 지표(감도·대역폭) 가중합 비용으로 PID 이득을 미분 없이 찾는 패턴 — 보상 가중치 탐색에도 같은 2단 구조 사용 가능
- 함정: 트림은 BOBYQA 단독, maxeval=100000, initial_step 0.05 고정

```
opt_glb = Opt(:GN_DIRECT_L, length(x0))
(minf, minx, exit_flag) = optimize(opt_glb, x0)
#second pass with local optimizer
opt_loc = Opt(:LN_BOBYQA, length(x0))
```

