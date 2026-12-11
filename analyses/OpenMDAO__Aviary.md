# OpenMDAO/Aviary

## 개요
NASA 항공기 개념설계·임무 최적화(OpenMDAO + dymos collocation). 기울기 기반(IPOPT/SNOPT) 다분야 최적화의 모델 조립 계층.

## 속도 주장
없음.

## 기법
1. **노드 축 벡터화 + 대각 부분미분** (`mission/energy_state/ode/range_rate.py`): `declare_partials(rows=arange, cols=arange)`.
2. **전체 야코비안 색칠 기본 켬** (`core/aviary_problem.py::add_driver`).
3. **엔진 덱 메타모델 보간** (`subsystems/propulsion/engine_deck.py`, `utils/data_interpolator_builder.py`): 구조/반구조 격자, 스로틀 정규화, 아이들 외삽.
4. **재시작 웜 스타트** (`run_aviary_problem(restart_filename=...)`).

## 검증·측정
`validation_cases/benchmark_tests/test_bench_*.py`: SNOPT 기준값 대비 rtol 2e-3. `run_all_benchmarks.py`가 BENCH 결과 표 생성(시간 아닌 정확도).

## 반면교사
없음(관찰 범위).

## 출처
- https://github.com/OpenMDAO/Aviary/blob/6d00a271db151abe465a7f121c61ee997e4fc350/aviary/mission/energy_state/ode/range_rate.py
- https://github.com/OpenMDAO/Aviary/blob/6d00a271db151abe465a7f121c61ee997e4fc350/aviary/core/aviary_problem.py
- https://github.com/OpenMDAO/Aviary/blob/6d00a271db151abe465a7f121c61ee997e4fc350/aviary/subsystems/propulsion/engine_deck.py
- https://github.com/OpenMDAO/Aviary/blob/6d00a271db151abe465a7f121c61ee997e4fc350/aviary/validation_cases/benchmark_tests/test_bench_GwGm.py
