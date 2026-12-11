# 획득함수 최적화를 벡터화 전략(Eagle/무작위) + jax.lax.fori_loop 로 jit 한 번에(제안 배치 25, 최대 75,000 평가) (`vectorized-acquisition-local-search`)

- 분류: `vectorization`
- 병목: `launch-overhead`, `python-overhead`
- 사용 저장소: 2개

다른 이름: 여러 국소 탐색의 이웃을 모아 획득함수를 한 번에 배치 평가 / 획득함수 최적화를 벡터화 전략(Eagle/무작위) + jax.lax.fori_loop 로 jit 한 번에(제안 배치 25, 최대 75,000 평가)

## 사례

### [automl/SMAC3](../../analyses/automl__SMAC3.md)

- 근거: [smac/acquisition/maximizer/local_search.py · LocalSearch._search (vectorization_min_obtain=2, vectorization_max_obtain=64)](https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/acquisition/maximizer/local_search.py)
- 학습에 쓰는 법: 대리모델 위 획득함수 최대화는 후보를 배치로 묶어 모델 predict 호출 수를 줄인다(파이썬 오버헤드 감소).
- 함정: 한 번에 얻는 이웃 수는 2→64 로 적응. 너무 크면 개선 못 하는 이웃까지 평가

```
# Set up additional variables required to do vectorized local search
obtain_n = [self._vectorization_min_obtain] * num_candidates
```

### [google/vizier](../../analyses/google__vizier.md)

- 근거: [vizier/_src/algorithms/optimizers/vectorized_base.py · VectorizedOptimizer.__call__](https://github.com/google/vizier/blob/e2831ef6b072508e2943fee447198cc7dc7b57a9/vizier/_src/algorithms/optimizers/vectorized_base.py), [vizier/_src/algorithms/optimizers/eagle_strategy.py · VectorizedEagleStrategy](https://github.com/google/vizier/blob/e2831ef6b072508e2943fee447198cc7dc7b57a9/vizier/_src/algorithms/optimizers/eagle_strategy.py)
- 학습에 쓰는 법: 대리모델 위 탐색 루프 전체를 장치에서 jit 한 번으로 — 호스트 왕복 없음.
- 함정: use_fori=False 면 파이썬 for — 디버그엔 좋지만 느림
- 함정: max_duration 정지는 파이썬 루프에서만 의미(fori 는 고정 반복)

```
new_features = self.strategy.suggest(suggest_seed, state=state, n_parallel=parallel_dim)
new_rewards = eval_score_fn(new_features)
new_state = self.strategy.update(update_seed, state, new_features, new_rewards)
if self.use_fori: _, best_results, _ = jax.lax.fori_loop(...)
```

