# 임계 사건 근접 구간에서만 세밀 시간스텝(dt_fine)으로 전환 (`two-tier-event-dt`)

- 분류: `convergence-control`
- 병목: `numerical-drift`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [emircansurucu/missile-guidance-sim](../../analyses/emircansurucu__missile-guidance-sim.md)

- 근거: [sim_engine.m · sim_engine](https://github.com/emircansurucu/missile-guidance-sim/blob/ed26e8b8c29d588211186762e0877dbffdb5ee61/sim_engine.m)
- 학습에 쓰는 법: CPU 단일 궤적 평가나 접촉·종말 근접 구간 정밀도 검증에서 전체 구간을 미세 스텝으로 적분하지 않고 계산량을 줄이는 데 활용한다.
- 함정: 매 스텝 거리 확인을 위해 상대기하 함수를 중복 호출하며, 세밀 스텝 진입 시 로그 배열 크기가 성긴 dt 기준으로 산정돼 이후 로그가 누락될 수 있음
- 함정: GPU 배치 시뮬레이션에서는 개체별 dt 분기가 워프 분기를 유발하므로 고정 서브스텝이나 마스크 방식이 유리함

```
if geo_check.R < 1000
    dt = cfg.dt_fine;
else
    dt = cfg.dt;
end
```

