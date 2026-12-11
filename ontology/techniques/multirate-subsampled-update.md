# 정수 배수 하위 샘플링으로 다중 주기 이산 갱신 (`multirate-subsampled-update`)

- 분류: `training-loop`
- 병목: `python-overhead`, `wallclock-eval-cost`
- 사용 저장소: 3개

다른 이름: 물리 주기를 제어·카메라 주기의 정수배로 강제하고 나머지 스텝은 건너뜀 / 센서별 갱신 주기 데코레이터(누적 dt 가 주기 넘을 때만 계산) / 정수 배수 하위 샘플링으로 다중 주기 이산 갱신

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

### [e271828e/Flight.jl](../../analyses/e271828e__Flight.jl.md)

- 근거: [lib/FlightCore/src/modeling.jl · Subsampled](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightCore/src/modeling.jl), [lib/FlightCore/src/modeling.jl · f_periodic!(::Conditional, ...)](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightCore/src/modeling.jl)
- 학습에 쓰는 법: 물리는 빠른 dt, 제어·관측은 K 배 느린 주기로 돌려 정책 호출·센서 계산 횟수를 줄인다(공유 카운터 1개로 판정)
- 함정: Δt 는 연속 적분 dt 와 별개, Inf 금지(주석)

```
struct Subsampled{D <: ModelDefinition} <: ModelDefinition
    md::D
    K::Int #parent-relative sampling period multiplier
end
(mdl._n[] % mdl._N == 0) && f_periodic!(Unconditional(), mdl, args...)
```

### [jjshoots/PyFlyt](../../analyses/jjshoots__PyFlyt.md)

- 근거: [PyFlyt/core/aviary.py · Aviary.reset (updates_per_step, all_ratios 검사)](https://github.com/jjshoots/PyFlyt/blob/0b99e281aeb12a0ac070c1db89335f6ba06d65a6/PyFlyt/core/aviary.py), [PyFlyt/core/drones/quadx.py · QuadX.update_control (physics_step % physics_control_ratio), update_last (physics_camera_ratio)](https://github.com/jjshoots/PyFlyt/blob/0b99e281aeb12a0ac070c1db89335f6ba06d65a6/PyFlyt/core/drones/quadx.py)
- 학습에 쓰는 법: 정책 주기(예 30 Hz)와 물리 주기(240 Hz)를 정수 배로 묶어 env.step 한 번에 하위 물리 스텝을 몰아 돌리고 제어·렌더는 필요한 스텝에서만
- 함정: 비율이 정수가 아니면 assert/예외 — 설정 단계에서 막음
- 함정: 에이전트 한 스텝 = 가장 느린 제어기 한 주기

```
all_control_hz = [int(1.0 / drone.control_period) for drone in self.drones]
self.updates_per_step = int(self.physics_hz / np.min(all_control_hz))
if physics_step % self.physics_control_ratio != 0:
    return
```

