# turbo-sim/pysolver_view

## 개요
비선형 연립방정식(LM·Powell hybrid·Newton·Gauss-Newton)과 제약 최적화(SLSQP·Pounce IPM/SQP·pygmo)를 객체지향 문제 정의로 감싸고, 수렴 이력·KKT 진단·평가 횟수 회계를 붙인 파이썬 패키지. 학습 고속화와 직접 관련은 적지만 "같은 점 재평가 제거"와 "공정한 타이밍 실험 설계"가 재사용 가치가 높다. relevance: partial.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| (없음) | - | 결과 표(RESULTS.md)는 생성물이라 트리에 없음 |

## 기법
### 1. 같은 점 재평가 캐시 (same-input-eval-cache)
- 병목: 목적·제약·기울기 콜백이 같은 x 로 모델을 여러 번 부름
- 위치: `src/pysolver_view/optimization/evaluation.py` `OptimizationEvaluation._evaluate_fitness`
```python
if use_cache and self.cache["x"] is not None and np.array_equal(point, self.cache["x"]):
    return self.cache["fitness"].copy()
```
- 함정: 허용오차가 아닌 정확 비교. FD·complex-step 탐침이 엉뚱한 캐시를 쓰지 않게.
- 학습에 쓰는 법: 시뮬 기반 보상/파라미터 최적화에서 같은 점 호출 1회로.

### 2. 야코비안 열 평형화 (jacobian-column-equilibration, 신규)
- `roots/solvers/scaling.py` `JacobianScaling.update`: 로그 공간 열 노름, 첫 야코비안 중앙값 기준, 최대값만 갱신해 계수 단조 감소, [√eps, 1/√eps] 제한.
- 효과: 단위가 섞인 문제(K vs Pa)의 조건수 개선. 수치 발표 없음.

### 3. 엄격한 타이밍 실험 (interleaved-ab-measurement, amdahl-split-timing)
- `docs/development/timing.md`: 무작위·교차 21 라운드, 배치 5, 워밍업 3, BLAS 1스레드(NumPy import 전), 깨끗한 실행/계측 실행 분리, 솔버 오버헤드 = 계측 총시간 - 잔차 - 야코비안.
- 네이티브 커널 시간을 0 으로 쓰지 않고 "없음"으로 표기하는 원칙.

### 4. 평가 예산·정의역 오류 (eval-budget-domain-error, 신규)
- `roots/solvers/evaluation.py` `ModelEvaluator.residual`: nfev 예산 초과 시 BudgetExhausted, 비유한 잔차는 DomainError.

## 검증·측정
- 네이티브/래퍼 해를 독립 KKT·실현성 감사로 대조, 해석 야코비안은 중심차분과 대조, 사후 물리 단조성 검사.

## 반면교사
- 계측이 켜진 시간을 총시간으로 보고하는 것(저장소가 명시적으로 피함).

## 출처
- https://github.com/turbo-sim/pysolver_view/blob/6826078ae0901e24782a804d05c90a993bec476c/src/pysolver_view/optimization/evaluation.py
- https://github.com/turbo-sim/pysolver_view/blob/6826078ae0901e24782a804d05c90a993bec476c/src/pysolver_view/roots/solvers/scaling.py
- https://github.com/turbo-sim/pysolver_view/blob/6826078ae0901e24782a804d05c90a993bec476c/src/pysolver_view/roots/solvers/evaluation.py
- https://github.com/turbo-sim/pysolver_view/blob/6826078ae0901e24782a804d05c90a993bec476c/docs/development/timing.md
