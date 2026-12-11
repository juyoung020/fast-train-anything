# Setuav/PyThrust

## 개요
전기 추진계(프로펠러·모터·배터리) 작동점 해석. relevance: partial — 속도 수치는 없지만 **배치 근찾기 구조**가 참고할 만함.

## 속도 주장
없음.

## 기법
1. **배치 브래킷 + 마스크 Illinois regula falsi** (`pythrust/propeller/bem.py::solve_stations`): 모든 스테이션을 64점 격자로 평가해 부호변화 브래킷(비유도 흐름에 가장 가까운 근), 이후 active 마스크로 최대 60회·tol 1e-14 동시 갱신, 실패는 NaN+converged=False.
2. **np.where 마스크 + any() 조기 종료**.
3. **물리 한계 브래킷** (`pythrust/propulsion/solver.py`): rpm_min=최대 전진비, rpm_max=KV×전압×스로틀, brentq, 실패는 infeasible 점.

## 검증
`tests/test_golden.py`: 커밋 489e7ab 출력 REL_TOL 1e-9 고정. QPROP·APC 데이터 대조 테스트.

## 반면교사
없음(작동점 단위 brentq 는 스칼라 파이썬 루프 — 추정: 대량 스윕 시 병목).

## 출처
- https://github.com/Setuav/PyThrust/blob/2cf072e0457d9824e4ba0797fa828ce1e2243ae0/pythrust/propeller/bem.py
- https://github.com/Setuav/PyThrust/blob/2cf072e0457d9824e4ba0797fa828ce1e2243ae0/pythrust/propulsion/solver.py
- https://github.com/Setuav/PyThrust/blob/2cf072e0457d9824e4ba0797fa828ce1e2243ae0/tests/test_golden.py
