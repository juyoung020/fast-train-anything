# CMA-ES/pycma

## 개요
파이썬 CMA-ES 참조 구현(별 1.3k). 연산 자체는 NumPy, 속도는 (1) 세대당 선형대수 비용 줄이기, (2) 평가 횟수 줄이기, (3) 평가 병렬화로 얻는다. 학습 관점에서는 HPO·보상 가중치·정책 직접 탐색 도구.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| 없음(수치 벤치 미발표) | - | Rastrigin "보통 5번 재시작 후 전역 최적"은 docstring 서술 |

## 기법
1. **지연 고유분해** — `cma/sampler.py::GaussFullSampler.update_now`. O(n³) `eigh`를 `lazy_update_gap` 세대마다만. 간격은 `1/(c1+cmu)/N/10`(evolution_strategy.py)으로 학습률에 맞춰 자동. 함정: 간격 과대 시 표본과 C 불일치.
2. **대각·저랭크 공분산** — `CMA_diagonal`(초반 `100*N/sqrt(λ)` 세대 대각), `restricted_gaussian_sampler.py::GaussVkDSampler` C=D(I+VVᵀ)D, O(Nk²+k³). 고차원 정책 탐색용.
3. **병렬 평가** — `optimization_tools.py::EvalParallel2`(multiprocessing Pool `apply_async`+timeout), `interfaces.py::optimize(n_jobs=)`. ask-tell 구조가 병렬화를 쉽게 함.
4. **IPOP/BIPOP 재시작** — `fmin2(restarts, incpopsize=2, bipop)`.
5. **lq-CMA 대리모델** — `fitness_models.py::SurrogatePopulation`: 선형→대각→완전 2차 회귀, 순위 가중, 모델-실제 Kendall τ ≥ 0.85일 때만 모델 순위 신뢰.
6. **다중 종료 조건** — tolfun/tolfunhist/tolx/tolstagnation/tolxstagnation/tolconditioncov/tolfacupx/timeout.
7. **거울 표본** — `CMA_mirrors`, selective with delay.

학습에 쓰는 법: 학습 1회가 평가 1회인 HPO라면 (5)+(3)+(6) 조합이 벽시계를 가장 줄인다.

## 검증·측정
- `cma/test.py` doctest(평가 횟수 상한 assert), BBOB 벤치 함수, ERT/SP1 지표(`optimization_tools.py`).

## 반면교사
- 싼 목적함수를 프로세스 병렬화하면 손해(기본 n_jobs=0).

## 출처
- https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/sampler.py
- https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/evolution_strategy.py
- https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/fitness_models.py
- https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/restricted_gaussian_sampler.py
- https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/optimization_tools.py
