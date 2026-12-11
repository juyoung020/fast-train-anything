# automl/SMAC3

## 개요
베이지안 최적화 기반 HPO 패키지(별 1.3k, Python, BSD). 계산 커널 최적화가 아니라 "학습을 몇 번, 얼마나 길게 돌릴지"를 줄이는 쪽의 속도 기법이 핵심. RL·ML 학습 설정 탐색에 그대로 쓴다.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| 없음(정량 수치 없음) | README.md | 버전 간 궤적 그림만(benchmark/report) |

## 기법
1. **연속 반감/Hyperband** — `smac/intensifier/successive_halving.py::_compute_configs_and_budgets_for_stages`. 단계 수 = floor(log_eta(max/min)), 단계마다 설정 수 1/eta, 예산 eta배. 함정: 늦게 피는 설정 손실, 예산 사용 시 시드 1개.
2. **경주(racing)** — `intensifier.py::Intensifier.__iter__`: 도전자는 N=1부터, incumbent보다 나을 수 있으면 N*2 인스턴스/시드. `max_config_calls=3`.
3. **대리모델 재학습 상환** — `main/config_selector.py` `retrain_after=8`.
4. **무작위 설정 교차 삽입** — `random_design/probability_design.py`, 상수 예측 대리모델에 갇힘 방지.
5. **벡터화 국소 탐색** — `acquisition/maximizer/local_search.py::_search`, 이웃 2→64개씩 모아 획득함수 배치 평가, 방문 값 집합으로 중복 이웃 건너뜀, 시작점은 joblib loky로 분할.
6. **dask 비동기 병렬** — `runner/dask_runner.py` `wait(FIRST_COMPLETED)` 후 submit, scatter로 데이터 미리 배포.
7. **RF 트리 병렬 예측** — `model/random_forest/random_forest.py` `Parallel(require="sharedmem")`, 트리 간 분산을 불확실성으로.
8. **로그 스케일 비용** — `runhistory/encoder/log_scaled_encoder.py`.

학습에 쓰는 법: budget=학습 스텝, 시드=instance 로 두고 Hyperband+dask(GPU당 워커 1)로 돌리면 전체 학습량·대기시간을 동시에 줄인다.

## 검증·측정
- pytest CI. `benchmark/src/benchmark.py`가 버전별로 같은 과제를 시행 수·벽시계 궤적으로 비교.

## 반면교사
- 짧은 예산 순위와 최종 순위 상관이 낮은 문제(늦게 피는 정책)에 SH를 그대로 쓰면 좋은 설정을 잃는다 — min_budget을 충분히 크게.

## 출처
- https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/intensifier/successive_halving.py
- https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/intensifier/intensifier.py
- https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/main/config_selector.py
- https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/acquisition/maximizer/local_search.py
- https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/runner/dask_runner.py
- https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/model/random_forest/random_forest.py
