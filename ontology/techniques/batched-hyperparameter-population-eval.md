# 하이퍼파라미터 후보 J개를 쌓아 한 번의 일괄 Cholesky/GLS 로 평가 (`batched-hyperparameter-population-eval`)

- 분류: `vectorization`
- 병목: `python-overhead`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [the-dual-space/pysurrogate](../../analyses/the-dual-space__pysurrogate.md)

- 근거: [src/pysurrogate/dace/fit.py · batch_obj_grad](https://github.com/the-dual-space/pysurrogate/blob/1c8b257b2b01f0a9cd473aa3d649cbbf04b49784/src/pysurrogate/dace/fit.py)
- 학습에 쓰는 법: HPO·PBT 에서 작은 모델 후보 여러 개를 vmap/배치 텐서로 한꺼번에 평가해 파이썬 루프 비용을 없앤다.
- 함정: 메모리 J·n² — 표본 수 n 이 크면 후보 수를 나눠야 함(추정)

```
The batched, lock-step counterpart of a loop over ``fit``: it builds the stacked
``(J, n, n)`` correlation tensor and runs one batched Cholesky / GLS solve, so J theta
candidates cost a single set of LAPACK calls instead of J Python-level fits.
```

