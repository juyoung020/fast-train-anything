# turbo-sim/turboflow 분석

- 저장소: https://github.com/turbo-sim/turboflow (MIT, 59★), 읽은 커밋 `cd4b28be`
- 관련도: partial — GPU·병렬 고속화는 없음. 비선형 연립계를 **적은 반복으로 확실히 푸는** 수치 전략이 핵심.

## 개요
축류 터빈(및 원심 압축기) 평균선(meanline) 모델. 손실·편향·초크 하위 모델을 잔차 방정식으로 묶어 scipy `root`(hybr/lm)로 성능을 풀고, 같은 모델을 SLSQP/IPOPT/SNOPT 설계 최적화에 그대로 쓴다. 물성은 CoolProp HEOS를 직접 호출한다.

## 속도 주장
| 주장 | 출처 | 수치 |
|---|---|---|
| 방정식 지향 정식화가 순차(중첩 반복) 정식화보다 신뢰성·계산 효율이 좋다 | paper/paper.md | 수치 없음 |

## 기법
1. **방정식 지향 동시 풀이** (`equation-oriented-simultaneous-solve`)
   - 병목: 순차 모델은 단마다 내부 반복(초크·손실)이 중첩돼 평가 수가 폭증.
   - 구현: `performance_analysis.py` 의 `compute_single_operation_point`, 초크 조건도 `choking_criterion.evaluate_choking` 에서 잔차로 반환.
   - 학습에 쓰는 법: 트림·평형 계산의 내부 루프를 잔차 하나로 합쳐 뉴턴 한 번에 푼다.
2. **최근접 운전점 해로 웜 스타트** (`nearest-solution-warm-start`)
   ```python
   max_val = max(abs(value_1), abs(value_2), delta)
   deviation = abs(value_1 - value_2) / max_val
   return np.linalg.norm(deviation_array)
   ```
   - 상대 차이의 2-노름으로 거리를 재고, 각도(alpha_in)만 90도로 나눈다. 함정: 이전 모든 점을 선형 탐색한다.
3. **초기값 여러 개 x 풀이기 여러 개 재시도** (`multi-solver-multi-guess-fallback`): 지정 풀이기가 실패하면 hybr↔lm을 바꾸고, 그래도 안 되면 다음 초기값으로 넘어간다.
4. **LHS 표본 중 잔차가 최소인 것을 초기값으로** (`lhs-initial-guess-screening`): 풀이기를 돌리기 전에 잔차 노름만 싸게 평가해 고른다. 설계 최적화는 같은 LHS를 다중 시작점으로 쓴다(`design_optimization.py` `multistarts`).
5. **물리 기준값으로 미지수 정규화** (`decision-variable-scaling`): 속도는 분출속도 v0로, 엔트로피는 (s-s_min)/s_range로, 각도는 범위로 나눈다(`scale_values`).
6. **같은 x면 재평가 생략 캐시** (`same-input-eval-cache`): `OptimizationSolver.fitness/gradient` 가 `np.array_equal` 로 이전 x와 비교한다. 유한차분 중 호출은 캐시를 덮어쓰지 않게 `called_from_grad` 로 따로 처리한다.
7. **복소수 스텝 미분** (`complex-step-derivative`): 스텝 eps에서도 상쇄오차가 없다. 전진차분 기본 스텝 sqrt(eps), 중앙차분 eps^(1/3).
8. **매끄러운 max/min** (`smooth-max-min-approximation`): logsumexp/boltzmann/p-norm 세 방식.

## 검증·측정
- OS별 회귀 데이터(`tests/regression_data_{linux,windows}`)와 유효숫자 10자리로 비교한다.
- 수렴 이력에 grad_count·func_count·func_count_total(유한차분 포함)·잔차 노름을 남기고, `perf_counter` 로 경과 시간을 잰다.

## 반면교사
- 플랫폼 차이를 허용 오차가 아니라 OS별 기준 데이터를 따로 두는 방식으로 흡수한다.
- LHS 평가에서 bare `except` 로 실패 원인을 삼킨다.
- 최근접 탐색이 O(n)이라 운전점이 쌓이면 누적 O(n^2)이 된다.

## 출처
- https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/axial_turbine/performance_analysis.py
- https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/pysolver_view/optimization.py
- https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/pysolver_view/numerical_differentiation.py
- https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/math.py
- https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/paper/paper.md
- https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/tests/test_performance_analysis.py
