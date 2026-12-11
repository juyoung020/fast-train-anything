# flight-test-engineering/PSim-RCAM 분석

## 개요
GARTEUR RCAM 비선형 6DOF 민간 항공기 비행동역학 모델에 착륙장치 지면반력, 1차 액추에이터 지연, 터보팬 엔진 덱, FlightGear UDP 시각화를 결합한 Python 시뮬레이터. Numba `@jit`/`@jitclass`와 다중주기 비동기 워커(프로세스·스레드)로 400 Hz 실시간 루프를 지향한다. relevance: partial.

## 속도 주장
실측 벤치마크 수치는 없음(README상 목표 루프 주기 400 Hz, 엔진 덱 10 Hz, UDP 출력 60 Hz).

## 기법
- **Numba `jitclass` + 스칼라 전개 (`numba-jitclass-scalar-unpack`)**: `psim/physics.py`의 `FDMState`와 `psim/config.py`의 파라미터 사양을 Numba `jitclass`로 선언하고, 공력 미계수를 행렬 대신 스칼라 필드로 전개하며 `INV_INERTIA_TENSOR_b`를 초기화 시 미리 계산한다.
- **루프 전 더미 JIT 워밍업 (`jit-dummy-warmup`)**: `main.py`의 `compile_numba_functions`가 더미 상태로 물리·환경 Numba 함수를 사전 호출해 실시간 루프 도중 컴파일 지연을 막는다.
- **비동기 다중주기 워커 + 최신값 큐 (`async-multirate-worker-queue`)**: `psim/propulsion.py`의 `engine_worker`를 `mp.Process` + `maxsize=1` 큐로 10 Hz 실행하고, `psim/helpers.py`의 `disk_logging_worker`를 별도 스레드로 분리해 CSV I/O가 메인 루프를 막지 않게 한다.

## 검증·측정 방법
자동화된 단위 테스트, 참조 모델 대조, 성능 벤치마크 스크립트가 없다.

## 반면교사
- **SciPy `integrate.ode` ↔ Numba Python 래퍼 병목 (`psim/physics.py`)**: `RCAM_model`은 Numba로 컴파일했지만 적분기(`dopri5`)가 SciPy 객체라 `RCAM_model_wrapper` Python 함수를 매 RK 스테이지마다 거쳐야 한다. 적분기 루프 자체를 Numba에 통합해야 파이썬 오버헤드가 완전히 사라진다.
- **엔진 덱의 `pandas.DataFrame.query()` 보간 (`psim/propulsion.py`)**: `_interp_altMNPC`가 보간 1회당 문자열 쿼리 4번과 `to_numpy()`, `np.where`를 호출한다. 정적 3D 배열 + 균등/이분 인덱스(`table-interp-search`)로 바꾸면 멀티프로세스 격리 없이도 메인 루프에서 처리할 수 있다(추정).
- **핫패스 불필요 복사 (`psim/physics.py`)**: `array_interp`가 읽기 전용 테이블을 매번 `np.copy(data_array)`로 복사한다.
- **미규명 JIT 버그 방치 (`psim/physics.py`)**: `control_norm`에서 Numba 활성화 시 불안정 현상이 발생하자 주석 처리로 우회하고 테스트를 남기지 않았다.

## 출처
- https://github.com/flight-test-engineering/PSim-RCAM/blob/4df5641a8ec659a9546147a421f1d549d87cae07/main.py
- https://github.com/flight-test-engineering/PSim-RCAM/blob/4df5641a8ec659a9546147a421f1d549d87cae07/psim/physics.py
- https://github.com/flight-test-engineering/PSim-RCAM/blob/4df5641a8ec659a9546147a421f1d549d87cae07/psim/config.py
- https://github.com/flight-test-engineering/PSim-RCAM/blob/4df5641a8ec659a9546147a421f1d549d87cae07/psim/propulsion.py
- https://github.com/flight-test-engineering/PSim-RCAM/blob/4df5641a8ec659a9546147a421f1d549d87cae07/psim/environment.py
- https://github.com/flight-test-engineering/PSim-RCAM/blob/4df5641a8ec659a9546147a421f1d549d87cae07/psim/helpers.py
