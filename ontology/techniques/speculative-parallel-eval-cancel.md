# 후보점 투기적 병렬 평가 + 불필요분 취소 + 값 캐시 (`speculative-parallel-eval-cancel`)

- 분류: `gradient-free`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [openrocket/openrocket](../../analyses/openrocket__openrocket.md)

- 근거: [core/src/main/java/info/openrocket/core/optimization/general/ParallelExecutorCache.java · compute / waitFor / abort](https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/optimization/general/ParallelExecutorCache.java), [core/src/main/java/info/openrocket/core/optimization/general/multidim/MultidirectionalSearchOptimizer.java · optimize](https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/optimization/general/multidim/MultidirectionalSearchOptimizer.java)
- 학습에 쓰는 법: 비싼 시뮬 기반 하이퍼파라미터·설계 탐색에서 다음 단계 후보를 미리 병렬 평가하고 결정 후 나머지를 취소하면 벽시계가 준다.
- 함정: useExpansion·useCoordinateSearch 가 final false 라 실제로는 반사 단계만 병렬
- 함정: 취소된 점도 이미 끝났으면 캐시에 저장 — 버리지 않음

```
functionExecutor.compute(reflection);
if (useCoordinateSearch) functionExecutor.compute(coordinateSearch);
if (useExpansion) functionExecutor.compute(expansion);
functionExecutor.waitFor(reflection);
if (accept(reflection, currentValue)) functionExecutor.abort(coordinateSearch);
```

