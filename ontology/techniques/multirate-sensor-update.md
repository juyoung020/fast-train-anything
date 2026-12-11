# 물리 적분 주기와 추정 필터 갱신 주기를 누산기로 분리 (`multirate-sensor-update`)

- 분류: `kernel-structure`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [emircansurucu/missile-guidance-sim](../../analyses/emircansurucu__missile-guidance-sim.md)

- 근거: [sim_engine.m · sim_engine](https://github.com/emircansurucu/missile-guidance-sim/blob/ed26e8b8c29d588211186762e0877dbffdb5ee61/sim_engine.m)
- 학습에 쓰는 법: 고주파 물리 서브스텝 안에서 저주파 관측·필터·제어 갱신을 고정 주기로만 실행해 스텝당 연산비를 낮춘다.
- 함정: 누산기를 0으로 초기화하면 sample_counter가 filter_Ts를 초과한 잔여 시간이 버려져 위상 오차가 누적됨(잔차 차감 방식이 정확함)

```
sample_counter = sample_counter + dt;
if sample_counter >= filter_Ts - 1e-8
    ...
    sample_counter = 0;
end
```

