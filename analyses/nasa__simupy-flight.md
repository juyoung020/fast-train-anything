# nasa/simupy-flight 분석

## 개요
SimuPy 위 6-DOF 비행 시뮬. `Planet`(기구학·중력·대기·바람·측지)과 `Vehicle`(관성·공력·제어 콜백). commit 70754e6.

## 속도 주장
없음.

## 기법
1. **기호 유도 → CSE 생성 기구학** — `simupy_flight/kinematics.py` 는 `derivation/direct_eom.ipynb` 에서 생성된 코드(x0…x16 공통부분식).
2. **DAVE-ML → 코드** — `parse_daveml.py`: XML 식을 SymPy 로, 표는 `ndsplines.make_interp_spline`, `simupy.codegen.ModuleNumPyPrinter` 로 모듈 출력. F-16(NESC S119) 모델이 이 경로.
3. **쿼터니언 노름 제어 c_q** — 입력 [6] 이 쿼터니언 미분식에 `c_q*q_i` 항으로 들어감.

## 검증
NESC 6-DOF 대기권 사례 1~13 구현, `NESC_data/` 기준 궤적과 플롯 비교 + `regression_data/case_XX.npz` 로 열별 isclose(atol 1e-8~2.5e-7, rtol 1e-7~1e-9). 학습용 고속 비행 시뮬(예: GPU F-16)의 정답 대조 기준으로 쓰기 좋음.

## 출처
- https://github.com/nasa/simupy-flight/blob/70754e6916afc206e8c0abb386d1a9c98bf8f561/simupy_flight/kinematics.py
- https://github.com/nasa/simupy-flight/blob/70754e6916afc206e8c0abb386d1a9c98bf8f561/simupy_flight/parse_daveml.py
- https://github.com/nasa/simupy-flight/blob/70754e6916afc206e8c0abb386d1a9c98bf8f561/simupy_flight/__init__.py
- https://github.com/nasa/simupy-flight/blob/70754e6916afc206e8c0abb386d1a9c98bf8f561/nesc_test_cases/nesc_testcase_helper.py
