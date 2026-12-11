# jump-dev/MultiObjectiveAlgorithms.jl (MOA)

## 개요
JuMP/MathOptInterface 래퍼 Optimizer. 다목적 문제를 단일목적 부분문제 열로 바꿔 내부 솔버(HiGHS, Gurobi 등)를 반복 호출한다. 알고리즘: Lexicographic(기본), Dichotomy, Chalmet, ε-Constraint, Tamby-Vanderpooten(TV), Kirlik-Sayin, Dominguez-Rios, Sandwiching 등. relevance: partial (다목적 HPO·보상 가중치 탐색의 정확 방법).

## 속도 주장 (papers/Dowson_et_al_2026/final_results.out, 열 = 점 수 / 부분문제 수 / 초 / 내부 솔버 %)
| 목적 | n | 알고리즘 | 솔버 | 점 | 부분문제 | 초 | 내부% |
|---|---|---|---|---|---|---|---|
| 2 | 200 | Dichotomy | Gurobi | 34.7 | 68.9 | 1 | 88 |
| 2 | 200 | EpsilonConstraint | HiGHS | 405.4 | 813.8 | 351 | 100 |
| 2 | 200 | TV | Gurobi | 405.4 | 818.2 | 31 | 99 |
| 2 | 200 | TV | HiGHS | 405.4 | 818.6 | 366 | 100 |
| 4 | 50 | TV | Gurobi | 2240.1 | 20570.2 | 1042 | 68 |

핵심: 2목적은 시간의 99%가 내부 솔버. 바깥 알고리즘보다 솔버 선택이 12배를 좌우. 목적이 늘면 탐색 영역 관리(바깥) 비율이 32%까지 커진다.

## 기법
1. **제약 한 번 추가 + 우변만 수정** (`src/algorithms/TambyVanderpooten.jl::_minimize_multiobjective!`): ε 제약을 처음에 전부 추가하고 루프에선 `MOI.set(inner, ConstraintSet(), ci, LessThan(u_i-1))`만. 모델 재구성 비용과 솔버 내부 상태 손실을 피한다. 학습: MPC/HPO 내부 문제를 파라미터 갱신형으로.
2. **이웃 해 웜스타트**: `VariablePrimalStart`로 부모 탐색영역의 해를 넘김(지원 여부 확인 후).
3. **선택적 부가 계산 끄기**: `ComputeIdealPoint=false`로 목적 차원 수만큼의 풀이 절약.
4. **내부/전체 시간 분리**: `optimize_inner!`가 `solve_time_inner`, `subproblem_count` 누적 → 논문 표의 "내부%" 열. 병목 위치를 숫자로.
5. **시간 예산 전파**: `_check_premature_termination`이 남은 시간을 내부 솔버 `TimeLimitSec`로 설정.
6. **atol 지배 판정·반올림 정렬**: `filter_nondominated`, `_sort!`. HiGHS 마이너 버전 차이로 리눅스에서만 실패한 정렬 문제(#181)를 반올림 키로 해결.
7. **정수 목적 구조**: 강부등식 y<u 를 `u-1`로, nadir 상한을 `yN+1`로.
8. **함수 장벽**: 타입 안정성을 위해 `minimize_multiobjective!` → `_minimize_multiobjective!` 분리.
9. **알고리즘 적용표**: README 의 문제 유형별 표. Dichotomy 는 지지해만(68.9 부분문제), TV/ε 는 전체 전선(~818).

## 검증·측정
- `test/vOptLib.jl`: 알려진 비지배 집합 JSON 과 대조(reference parity).
- `papers/.../main.jl`: 인스턴스 10개 반복, 줄 단위 로그 append(중단 내성) 후 평균.

## 반면교사
- 부동소수 목적값 정렬을 그대로 두면 플랫폼별로 순서가 달라짐.

## 출처
- https://github.com/jump-dev/MultiObjectiveAlgorithms.jl/blob/5a03dbf8605614efca19a9cd63b02132b06523d1/src/algorithms/TambyVanderpooten.jl
- https://github.com/jump-dev/MultiObjectiveAlgorithms.jl/blob/5a03dbf8605614efca19a9cd63b02132b06523d1/src/MultiObjectiveAlgorithms.jl
- https://github.com/jump-dev/MultiObjectiveAlgorithms.jl/blob/5a03dbf8605614efca19a9cd63b02132b06523d1/papers/Dowson_et_al_2026/final_results.out
