# 시뮬레이션 전 로그 버퍼 사전 할당 및 간격 축소 기록 (`preallocated-decimated-logging`)

- 분류: `data-pipeline`
- 병목: `memory-bandwidth`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [emircansurucu/missile-guidance-sim](../../analyses/emircansurucu__missile-guidance-sim.md)

- 근거: [sim_engine.m · sim_engine](https://github.com/emircansurucu/missile-guidance-sim/blob/ed26e8b8c29d588211186762e0877dbffdb5ee61/sim_engine.m)
- 학습에 쓰는 법: 긴 에피소드 평가에서 매 스텝 동적 확장을 피하고 간격 기록 버퍼를 사전 할당하되, 학습 롤아웃 시에는 로깅 자체를 비활성화하는 플래그를 둔다.
- 함정: 동적 dt 축소 구간에서는 step 수 증가로 n_log 상한에 일찍 도달해 후반부 기록이 버려짐
- 함정: 스칼라 요약치만 필요한 몬테카를로 호출에서도 로그 버퍼 할당·기록·트림 비용을 그대로 지불함

```
max_steps = ceil(cfg.t_max / dt);
log_interval = round(cfg.log_dt / dt);
n_log = ceil(max_steps / log_interval) + 1;
data.T = zeros(1, n_log);
```

