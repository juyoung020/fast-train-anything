# bayesian-optimization/BayesianOptimization

- 커밋 `ec451235`, Python, MIT, 별 8.7k. sklearn GP 기반 베이지안 최적화.
- relevance: partial — 시뮬·학습 자체 가속은 아니지만 비싼 학습 실행의 HPO·설계 탐색에서 평가 수를 줄이는 수학적 최적화 재료.

## 속도 주장
| 주장 | 출처 |
|---|---|
| 없음 | — |

## 기법
### 1. 획득함수 최적화: 무작위 스캔 → 다중 시작 L-BFGS-B (`multistart-acq-optimization`)
```python
x_tries = space.random_sample(n_random)   # 10_000
ys = acq(x_tries)
idxs = np.argsort(ys)[:n_x_seeds]         # n_smart=10
for x_try in x_seeds:
    res = minimize(acq, x_try, bounds=continuous_bounds, method="L-BFGS-B")
```
- 위치: `bayes_opt/acquisition.py::_acq_min/_random_sample_minimize/_smart_minimize`.
- 혼합 정수면 `DifferentialEvolutionSolver(polish=False, init=xinit)`(15×차원, 앞쪽을 스캔 상위로 교체) 뒤 연속 변수만 `minimize`로 다듬음 (`mixed-integer-de-then-polish`).

### 2. 정수·범주 커널 변환 (`discrete-kernel-transform`)
- `IntParameter.kernel_transform = np.round`, `wrap_kernel(Matern(2.5), transform=...)` — GP가 계단 함수를 봄.

### 3. Constant Liar 비동기 병렬 (`constant-liar-batch`)
- 진행 중 점(dummies)에 max/mean/min/상수 목표를 넣은 복사 공간에 GP를 맞춰 제안. 평가 완료 점은 `np.isclose`로 제거. 예제는 tornado 서버 + 작업자 스레드.

### 4. 순차 영역 축소 SDR (`sequential-domain-reduction`)
- Stander & Craig 방식: 진동(gamma_osc 0.7)/이동(gamma_pan 1.0)/eta 0.9로 수축률, `minimum_window` 하한.

### 5. GP-Hedge, 탐색 계수 감쇠, 평가 캐시
- `GPHedge` softmax 이득 선택, UCB `kappa=2.576` + `exploration_decay`, `TargetSpace._cache`(점 튜플 키).

## 검증·측정
- `tests/` 단위 테스트(획득함수, SDR, 제약, 로거), 노트북 실행 테스트. 성능 벤치 없음.

## 반면교사
- `register`마다 `np.concatenate` 전체 복사(O(n²)).
- 매 제안 GP 처음부터 재학습 + 재시작 5회 → 관측 수천 개 이상이면 비현실적.

## 학습 가속에 쓰는 법
- 학습 HPO: 병렬 GPU면 Constant Liar, 정수 하이퍼파라미터는 IntParameter, 예산 후반 SDR.

## 출처
- https://github.com/bayesian-optimization/BayesianOptimization/blob/ec451235ec4c4c8782d7d10a83a59311c1937aa9/bayes_opt/acquisition.py
- https://github.com/bayesian-optimization/BayesianOptimization/blob/ec451235ec4c4c8782d7d10a83a59311c1937aa9/bayes_opt/target_space.py
- https://github.com/bayesian-optimization/BayesianOptimization/blob/ec451235ec4c4c8782d7d10a83a59311c1937aa9/bayes_opt/domain_reduction.py
- https://github.com/bayesian-optimization/BayesianOptimization/blob/ec451235ec4c4c8782d7d10a83a59311c1937aa9/bayes_opt/bayesian_optimization.py
- https://github.com/bayesian-optimization/BayesianOptimization/blob/ec451235ec4c4c8782d7d10a83a59311c1937aa9/bayes_opt/parameter.py
- https://github.com/bayesian-optimization/BayesianOptimization/blob/ec451235ec4c4c8782d7d10a83a59311c1937aa9/examples/async_optimization.py
