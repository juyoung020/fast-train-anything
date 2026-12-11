# pymor/pymor

## 개요
모델 차수 축소(MOR) 파이썬 라이브러리. 연산자·벡터배열 추상화 위에 POD/HAPOD, 축소기저(RB) 그리디, 경험적 보간(EI/DEIM), 균형절단·IRKA·Loewner, 잔차 오차추정, 무작위 선형대수를 구현. "비싼 시뮬을 학습 루프에 넣을 만큼 싸게 만드는" 핵심 수학. relevance: core.

## 속도 주장
없음(저장소 자체 수치 발표 없음).

## 기법
1. **오프라인/온라인 투영** (offline-online-projection, 신규) — `algorithms/projection.py` `project`/`ProjectRules`, `preassemble.py`. 아핀 분해 연산자를 기저에 미리 투영.
2. **EI/DEIM + 제한 연산자** (empirical-interpolation-restricted-op, 신규) — `algorithms/ei.py` `ei_greedy`/`deim`, `operators/ei.py` `EmpiricalInterpolatedOperator.apply`: 보간 DOF 와 그 의존 source DOF 만 평가.
3. **약한 그리디** (weak-greedy-error-estimator, 신규) — `greedy.py` `weak_greedy`/`rb_greedy`, atol·rtol·max_extensions 종료.
4. **잔차 오차추정** (residual-riesz-error-estimate, 신규) — `reductors/residual.py` `ResidualReductor`.
5. **HAPOD** (hierarchical-approximate-pod, 신규) — `algorithms/hapod.py` 트리 노드 비동기 POD.
6. **무작위 범위 탐색** (randomized-svd-subspace-iteration) — `rand_la.py` `RandomizedRangeFinder(power_iterations)`.
7. **캐시** (persistent-disk-result-cache) — `core/cache.py` 메모리/디스크/영구 영역, `PYMOR_CACHE_DISABLE`.
8. **워커 풀** (worker-pool-scatter, 신규) — `pool.push`/`scatter_list`, MPI·ipyparallel.

## 학습에 쓰는 법
고충실 PDE·구조·유동 시뮬을 RL 환경으로 쓰려면: 스냅샷 수집 → (HA)POD 기저 → 아핀 항 오프라인 투영 + 비선형 항 DEIM → 오차추정기로 대리모델 신뢰 판정.

## 검증
- `src/pymortests` pytest.

## 출처
- https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/algorithms/ei.py
- https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/operators/ei.py
- https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/algorithms/greedy.py
- https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/algorithms/hapod.py
- https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/core/cache.py
- https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/reductors/residual.py
