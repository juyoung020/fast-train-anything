# 이벤트·센서 샘플 시점을 강제 시간 노드로 쪼개지 않고 적응 스텝이 넘어간 뒤 dense_output 보간으로 평가 (`event-overshoot-dense-interp`)

- 분류: `divergence`
- 병목: `iteration-count`
- 사용 저장소: 1개

## 사례

### [RocketPy-Team/RocketPy](../../analyses/RocketPy-Team__RocketPy.md)

- 근거: [rocketpy/simulation/flight.py · Flight.__init__(time_overshoot=True), __process_overshootable_nodes, __setup_phase_time_nodes](https://github.com/RocketPy-Team/RocketPy/blob/d703905101a7019ef54cc455af28d2dcff6b5dc2/rocketpy/simulation/flight.py)
- 효과: claim: 일부 경우 실행 시간 크게 개선; source: rocketpy/simulation/flight.py; conditions: 트리거 샘플링이 촘촘할 때
- 학습에 쓰는 법: 고주파 센서·제어 샘플이 있는 시뮬에서 적분기 스텝을 샘플 주기에 묶지 않고 보간으로 관측을 만들어 적분 스텝 수를 줄인다.
- 함정: 이벤트 후 상태 변경(낙하산 전개)이 있으면 보간 시점에서 적분을 다시 시작해야 함

```
if self.time_overshoot is False:
    phase.time_nodes.add_parachutes(self.parachutes, phase.t, phase.time_bound)
    phase.time_nodes.add_sensors(self.rocket.sensors, phase.t, phase.time_bound)
...
interpolator = phase.solver.dense_output()
self.y_sol = interpolator(self.t)
```

