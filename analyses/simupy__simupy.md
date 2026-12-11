# simupy/simupy 분석

## 개요
파이썬 블록 다이어그램 동역학 시뮬 프레임워크. 시스템은 상태식/출력식/이벤트식, `BlockDiagram.simulate` 가 scipy `ode`(dopri5)로 적분. commit 1c2c43a.

## 속도 주장
없음.

## 기법
1. **기호 → CSE → numpy 코드** — `simupy/codegen.py` `process_funcs_to_print`: `sp.cse(expr, order='none')` 결과를 추가 대입문으로 출력, `ModuleNumPyPrinter` 로 모듈 파일 생성. simupy-flight 의 `kinematics.py` 가 이 생성물.
2. **기호 Jacobian** — `systems/symbolic.py` `update_state_jacobian_function`.
3. **이벤트 근 탐색** — `block_diagram.py`: 이벤트 부호 변화 감지 → `brentq`(xtol 2e-12) → 상태 갱신 후 재시작.
4. **결과 버퍼 예측 확장** — `SimulationResult.allocate_space`.
5. **이산 dt → max_step** — 이산 블록 최소 dt 를 연속 적분 최대 스텝으로.

## 학습에 쓰는 법
식 정의를 기호로 한 곳에 두고 CSE 코드 생성(손 포팅 금지) — CUDA 프린터로 바꾸면 커널 생성에도 같은 흐름.

## 반면교사
생성 코드가 스칼라 파이썬 함수 + scipy ode 스텝마다 콜백 → 대량 시뮬엔 부적합.

## 출처
- https://github.com/simupy/simupy/blob/1c2c43af5d2363b8e85628a0681d2598ee00dd00/simupy/codegen.py
- https://github.com/simupy/simupy/blob/1c2c43af5d2363b8e85628a0681d2598ee00dd00/simupy/block_diagram.py
- https://github.com/simupy/simupy/blob/1c2c43af5d2363b8e85628a0681d2598ee00dd00/simupy/systems/symbolic.py
