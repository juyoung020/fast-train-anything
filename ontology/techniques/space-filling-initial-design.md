# 첫 시행은 탐색 공간 중심, 이후 num_seed_trials 까지 준무작위 (`space-filling-initial-design`)

- 분류: `hyperparameter-optimization`
- 병목: `sample-efficiency`, `wallclock-eval-cost`
- 사용 저장소: 3개

다른 이름: Sobol 초기 시행 수 규칙(2×파라미터 수, 총 예산의 1/5 이하, 최소 5) 후 GP BO 로 전환 / 대리모델·탐색 초기점을 maximin LHS 로, 기존 점 회피 증분 설계 / 첫 시행은 탐색 공간 중심, 이후 num_seed_trials 까지 준무작위

## 사례

### [facebook/Ax](../../analyses/facebook__Ax.md)

- 근거: [ax/generation_strategy/dispatch_utils.py · calculate_num_initialization_trials](https://github.com/facebook/Ax/blob/4180d5fd07beec92575f7d051a1dc043768d9fb8/ax/generation_strategy/dispatch_utils.py), [ax/generation_strategy/dispatch_utils.py · choose_generation_strategy_legacy](https://github.com/facebook/Ax/blob/4180d5fd07beec92575f7d051a1dc043768d9fb8/ax/generation_strategy/dispatch_utils.py)
- 학습에 쓰는 법: 학습 시행 예산 N 이 정해졌을 때 탐색/활용 비율을 규칙으로 정한다.
- 함정: 배치 시행이면 초기화 1회. 이미 완료된 초기 시행 수만큼 차감 가능
- 함정: 고차원은 SAASBO(희소 축 사전분포) 옵션

```
ret = 2 * num_tunable_parameters
if num_trials is not None: ret = min(ret, num_trials // 5)
return max(ret, 5)
```

### [google/vizier](../../analyses/google__vizier.md)

- 근거: [vizier/_src/algorithms/designers/gp_bandit.py · VizierGPBandit (_num_seed_trials)](https://github.com/google/vizier/blob/e2831ef6b072508e2943fee447198cc7dc7b57a9/vizier/_src/algorithms/designers/gp_bandit.py)
- 학습에 쓰는 법: 기본값 근처(중심)를 먼저 확인해 기준선을 확보.

### [the-dual-space/pysampling](../../analyses/the-dual-space__pysampling.md)

- 근거: [src/pysampling/algorithms/lhs.py · LatinHypercubeSampling](https://github.com/the-dual-space/pysampling/blob/e509d965bc01fdca76443475c8c714e09ee55817/src/pysampling/algorithms/lhs.py)
- 효과: claim: 랜덤보다, 대개 Sobol 보다 간격·불일치도 모두 우수(문서 주장); source: src/pysampling/algorithms/lhs.py; conditions: criterion=maxmin, n_iter=20
- 학습에 쓰는 법: HPO·초기조건 풀(ic-pool) 구성에서 비싼 평가 전 초기 후보를 maximin LHS 로 뽑고, 추가분은 Xp 로 기존 점을 피한다.
- 함정: Riesz 는 최소거리는 최대지만 1차원 투영이 무너져 불일치도엔 나쁨(문서 명시)

```
``Xp`` is an optional ``(m, n_dim)`` array of existing points to keep the new
sample *away* from: under ``criterion="maxmin"`` the maximized minimum distance
spans both the new points and their distance to ``Xp``
```

