# jjshoots/PyFlyt

## 개요
PyBullet(CPU) 기반 UAV RL 시뮬레이터. 쿼드로터·고정익·로켓, Gymnasium·PettingZoo(공중전 dogfight 포함) 환경. 구조는 기체 객체별 파이썬 루프(`Aviary.step`).

## 속도 주장
발표 수치 없음.

## 기법
1. **정수배 다중 주기** (`PyFlyt/core/aviary.py::Aviary.reset`, `quadx.py::update_control`): `updates_per_step = physics_hz / min(control_hz)`, 비율이 정수인지 검사. 제어·카메라는 `physics_step % ratio`일 때만. 학습: 정책 30 Hz / 물리 240 Hz를 env.step 하나로 묶기.
2. **렌더·카메라 지연 계산**: 렌더 모드일 때만 RTF 계산(주석: "this actually adds considerable overhead").
3. **numba njit 소형 함수** (`compile_helpers.py::jitter`, `motors.py::_jitted_compute_thrust_torque`): 추력·토크, 회전행렬만 njit. 함정: numba 문법 제약(`[...,0]`), 바깥 루프는 여전히 파이썬.
4. **[n,n] 교전 판정 브로드캐스트** (`ma_fixedwing_dogfight_env.py::_compute_combat_state`): separation, 각도, 오프셋, 원뿔·사거리·추격 → 명중을 한 번에. 대각선 NaN 주의. 공중전 보상 설계에 바로 응용 가능.

## 검증·측정
`tests/test_gym_envs.py`, `tests/test_pz_envs.py` — API·스모크 수준. 성능 벤치 없음.

## 반면교사
- 물리 스텝마다 기체별 리스트 컴프리헨션 4회 + 접촉점 파이썬 루프.
- 모터별 `applyExternalForce` 개별 호출.
- 핫패스 assert(`np.all` 범위 검사).

## 출처
- https://github.com/jjshoots/PyFlyt/blob/0b99e281aeb12a0ac070c1db89335f6ba06d65a6/PyFlyt/core/aviary.py
- https://github.com/jjshoots/PyFlyt/blob/0b99e281aeb12a0ac070c1db89335f6ba06d65a6/PyFlyt/core/abstractions/motors.py
- https://github.com/jjshoots/PyFlyt/blob/0b99e281aeb12a0ac070c1db89335f6ba06d65a6/PyFlyt/core/utils/compile_helpers.py
- https://github.com/jjshoots/PyFlyt/blob/0b99e281aeb12a0ac070c1db89335f6ba06d65a6/PyFlyt/pz_envs/fixedwing_envs/ma_fixedwing_dogfight_env.py
