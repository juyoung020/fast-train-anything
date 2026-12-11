# 물리 주기를 제어·카메라 주기의 정수배로 강제하고 나머지 스텝은 건너뜀 (`multirate-integer-decimation`)

- 분류: `training-loop`
- 병목: `python-overhead`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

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

