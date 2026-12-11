# 센서별 갱신 주기 데코레이터(누적 dt 가 주기 넘을 때만 계산) (`sensor-rate-decimation`)

- 분류: `training-loop`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PegasusSimulator/PegasusSimulator](../../analyses/PegasusSimulator__PegasusSimulator.md)

- 근거: [extensions/pegasus.simulator/pegasus/simulator/logic/sensors/sensor.py · Sensor.update_at_rate](https://github.com/PegasusSimulator/PegasusSimulator/blob/e13dc659686b09fffb05275988b70e5dc66983da/extensions/pegasus.simulator/pegasus/simulator/logic/sensors/sensor.py)
- 학습에 쓰는 법: 물리보다 느린 센서·관측은 필요한 주기에만 계산(배치 환경에선 마스크 버전으로)
- 함정: 누적 시간을 0 으로 리셋해 주기 오차가 쌓임(나머지 이월 없음) — 실제 갱신률이 설정보다 낮아질 수 있음(추정)

```
def wrapper(self, state: State, dt: float):
    self._total_time += dt
    if self._total_time >= self._update_period or self._first_update:
        result = fnc(self, state, self._total_time)
        self._total_time = 0.0
```

