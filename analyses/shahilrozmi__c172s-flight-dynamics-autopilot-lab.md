# shahilrozmi/c172s-flight-dynamics-autopilot-lab 분석

## 개요
13상태 쿼터니언 비선형 C172S 항공기 모델과 13상태 자동조종장치(총 26상태, 58개 공개 신호)를 MATLAB 참조 구현과 독립 Simulink 모델로 병행 운영하며 백엔드 동등성·회귀 검증에 집중한 연구용 랩. 수치 최적화·병렬화보다는 이중 백엔드 검증 체계와 핫루프 방어 코드의 성능 대가가 두드러진다. relevance: partial.

## 속도 주장
| 백엔드 | quick-demo 벽시계 시간 | 최대 절대오차 (58신호) | 출처 |
|---|---:|---:|---|
| MATLAB 참조 | 33.37 s | 기준 | `README.md` |
| Simulink 독립 모델 | 2.13 s (15.7x) | 5.00e-12 | `README.md` |

## 기법
- **이중 백엔드 58신호 동등성 검증 (`reference-parity-test`)**: `compareC172sNonlinearAutopilotBackends.m`이 26개 상태·7개 제어·25개 진단 신호의 최대 절대오차(`<= 3.0e-7`)뿐 아니라 모드·포화 같은 이산 신호의 정확 일치(`isequal`)까지 동시에 검증한다.
- **진단 계산과 RK4 `k1` 공유 (`reuse-diagnostic-as-rk-stage`)**: `simulateC172sNonlinearAutopilot.m`이 스텝 진단 기록에 필요한 `closedLoopDerivative` 호출에서 미분값 `k1`을 함께 받아 RK4 첫 스테이지로 재사용함으로써 스텝당 RHS 호출을 5회에서 4회로 줄인다.
- **지연 보조 계산 (`lazy-auxiliary-compute`)**: `c172sRigidBody6DofEom.m`이 `if nargout > 1`일 때만 에너지·각운동량 등 보조 구조체를 계산한다.
- **스케일된 경계 뉴턴 트림 (`scaled-bounded-newton-linesearch`)**: `solveC172sNonlinearTrim.m`이 잔차 스케일링, `rcond < 1e-12` 조건수 검사, 경계 클램핑 백트래킹 선탐색(`0.5^k`)으로 비선형 트림을 안정적으로 푼다.

## 검증·측정 방법
28개 회귀 게이트(`runAllNonlinearAutopilotChecks.m`), 57개 랩 감사, 8개 백엔드 감사, SHA-256 파일 무결성 매니페스트, MATLAB-Simulink 58신호 교차 검증(`4.55e-13`~`5.00e-12`).

## 반면교사
- **핫루프 내부 방어 검증 남용 (`c172sRigidBody6DofEom.m`)**: 매 RK4 스테이지마다 `validateattributes` 6회, `isfield` 루프, `norm(I-I.','fro')`, `chol(I)` 양의정부호 검사, `I \ (...)` 선형풀이를 반복한다. 상수 모델 검증과 `inv(I)` 계산을 초기화 1회로 올리지 않은 것이 MATLAB 33.37 s 지연의 큰 원인이다(추정).
- **컬럼-메이저 배열의 행 방향 쓰기 (`simulateC172sNonlinearAutopilot.m`)**: `result.plantState(k,:) = ...`처럼 시간 축을 첫 차원으로 두어 매 스텝 비연속 메모리 쓰기를 수행한다.

## 출처
- https://github.com/shahilrozmi/c172s-flight-dynamics-autopilot-lab/blob/e4a6152847aec23a392f9c68ade67b36b33a40ce/README.md
- https://github.com/shahilrozmi/c172s-flight-dynamics-autopilot-lab/blob/e4a6152847aec23a392f9c68ade67b36b33a40ce/c172sRigidBody6DofEom.m
- https://github.com/shahilrozmi/c172s-flight-dynamics-autopilot-lab/blob/e4a6152847aec23a392f9c68ade67b36b33a40ce/simulateC172sNonlinearAutopilot.m
- https://github.com/shahilrozmi/c172s-flight-dynamics-autopilot-lab/blob/e4a6152847aec23a392f9c68ade67b36b33a40ce/compareC172sNonlinearAutopilotBackends.m
- https://github.com/shahilrozmi/c172s-flight-dynamics-autopilot-lab/blob/e4a6152847aec23a392f9c68ade67b36b33a40ce/solveC172sNonlinearTrim.m
