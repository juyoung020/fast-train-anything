# upb-lea/gym-electric-motor

## 개요
전기 구동계(전원 → 컨버터 → 모터 → 기계 부하)를 ODE로 묶은 Gymnasium RL 환경. 연속(cont)·스위칭(finite) 제어, 전류·속도·토크 제어 과제. 단일 환경 numpy.

## 속도 주장
없음.

## 기법
1. **상수 행렬 × 특징 벡터** (`permanent_magnet_synchronous_motor.py::_update_model`, `synchronous_motor.py::electrical_ode`): 파라미터 바뀔 때 행렬 1회 구성, 평가는 `np.matmul` 하나. 배치·GPU 포팅에 유리한 형태.
2. **해석 야코비안 자동 전달** (`physical_systems.py::SCMLSystem.__init__`): `HAS_JACOBIAN`이면 LSODA/Radau/BDF에 jac.
3. **Euler 하위 스텝 + nsteps==1 전용 경로** (`solvers.py::EulerSolver`).
4. **미분 버퍼 재사용** (`_system_eq_placeholder`).
5. **기준 신호 일괄 생성** (`subepisoded_reference_generator.py`).

## 검증·측정
모듈별 pytest. 벤치 없음.

## 반면교사
스위칭 시점마다 파이썬 리스트 컴프리헨션 + integrate 호출.

## 출처
- https://github.com/upb-lea/gym-electric-motor/blob/b474daf9cf1ef55e9161009cb06bb996072d0df0/src/gym_electric_motor/physical_systems/physical_systems.py
- https://github.com/upb-lea/gym-electric-motor/blob/b474daf9cf1ef55e9161009cb06bb996072d0df0/src/gym_electric_motor/physical_systems/solvers.py
- https://github.com/upb-lea/gym-electric-motor/blob/b474daf9cf1ef55e9161009cb06bb996072d0df0/src/gym_electric_motor/physical_systems/electric_motors/permanent_magnet_synchronous_motor.py
- https://github.com/upb-lea/gym-electric-motor/blob/b474daf9cf1ef55e9161009cb06bb996072d0df0/src/gym_electric_motor/reference_generators/subepisoded_reference_generator.py
