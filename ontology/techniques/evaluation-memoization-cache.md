# 탐색 위치(정수 인덱스 튜플) 키로 목적값을 캐시해 재평가 생략 (`evaluation-memoization-cache`)

- 분류: `data-pipeline`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [gfo-project/Gradient-Free-Optimizers](../../analyses/gfo-project__Gradient-Free-Optimizers.md)

- 근거: [src/gradient_free_optimizers/_memory.py · CachedObjectiveAdapter.__call__](https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/src/gradient_free_optimizers/_memory.py)
- 학습에 쓰는 법: HPO 에서 같은 설정 재시도를 캐시로 막고, 설정을 격자로 이산화해 적중률을 높인다.
- 함정: 탐색 공간을 격자로 이산화했기에 키가 정확히 일치 — 연속 공간이면 적중률 0
- 함정: 잡음 있는 목적(RL 평가)은 캐시가 첫 표본에 고정됨

```
pos_t = tuple(pos)
if self._storage.contains(pos_t):
    return self._storage.get(pos_t), params
else:
    result, params = self._call_objective(pos)
    self._storage.put(pos_t, result)
```

