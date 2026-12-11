# 여러 국소 탐색의 이웃을 모아 획득함수를 한 번에 배치 평가 (`vectorized-acquisition-local-search`)

- 분류: `vectorization`
- 병목: `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [automl/SMAC3](../../analyses/automl__SMAC3.md)

- 근거: [smac/acquisition/maximizer/local_search.py · LocalSearch._search (vectorization_min_obtain=2, vectorization_max_obtain=64)](https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/acquisition/maximizer/local_search.py)
- 학습에 쓰는 법: 대리모델 위 획득함수 최대화는 후보를 배치로 묶어 모델 predict 호출 수를 줄인다(파이썬 오버헤드 감소).
- 함정: 한 번에 얻는 이웃 수는 2→64 로 적응. 너무 크면 개선 못 하는 이웃까지 평가

```
# Set up additional variables required to do vectorized local search
obtain_n = [self._vectorization_min_obtain] * num_candidates
```

