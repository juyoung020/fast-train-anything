# 랜덤 포레스트 트리별 예측을 스레드 병렬(sharedmem)로 (`parallel-tree-predict`)

- 분류: `cpu-parallel`
- 병목: `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [automl/SMAC3](../../analyses/automl__SMAC3.md)

- 근거: [smac/model/random_forest/random_forest.py · all_trees_pred / predict_marginalized_over_instances_batch](https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/model/random_forest/random_forest.py)
- 학습에 쓰는 법: 트리 앙상블 대리모델의 평균·분산(트리 간 분산)을 병렬로 구해 획득함수 평가를 빠르게 한다.

```
n_jobs, _, _ = _partition_estimators(self.n_estimators, self.n_jobs)
Parallel(n_jobs=n_jobs, verbose=self.verbose, require="sharedmem")(...)
```

