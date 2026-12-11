# lsim!/bodemag! 용 작업공간 객체를 미리 만들어 재사용(스레드당 하나) (`reusable-workspace-inplace`)

- 분류: `memory-layout`
- 병목: `memory-capacity`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [JuliaControl/ControlSystems.jl](../../analyses/JuliaControl__ControlSystems.jl.md)

- 근거: [lib/ControlSystemsBase/src/timeresp.jl · LsimWorkspace](https://github.com/JuliaControl/ControlSystems.jl/blob/ed87b31bf2e7cccdf66f6ba2054e574ccc0405a8/lib/ControlSystemsBase/src/timeresp.jl), [lib/ControlSystemsBase/src/freqresp.jl · BodemagWorkspace](https://github.com/JuliaControl/ControlSystems.jl/blob/ed87b31bf2e7cccdf66f6ba2054e574ccc0405a8/lib/ControlSystemsBase/src/freqresp.jl)
- 학습에 쓰는 법: 반복 평가(최적화 내부 시뮬)에서 출력 버퍼를 사전 할당해 GC 를 없앤다.
- 함정: 스레드 간 공유 금지

```
Note: for threaded applications, create one workspace object per thread.
```

