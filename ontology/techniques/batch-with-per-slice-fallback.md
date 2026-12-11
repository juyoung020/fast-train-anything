# 일괄 연산 먼저, 실패하면 조각별로 재시도해 불가능 조각만 표시 (`batch-with-per-slice-fallback`)

- 분류: `divergence`
- 병목: `correctness-risk`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [the-dual-space/pysurrogate](../../analyses/the-dual-space__pysurrogate.md)

- 근거: [src/pysurrogate/dace/fit.py · _cholesky_batch](https://github.com/the-dual-space/pysurrogate/blob/1c8b257b2b01f0a9cd473aa3d649cbbf04b49784/src/pysurrogate/dace/fit.py)
- 학습에 쓰는 법: 배치 환경 스텝에서 일부 개체가 발산해도 전체를 버리지 말고 마스크로 해당 개체만 리셋한다.
- 함정: 흔한 경우(모두 가능)는 빠르고, 실패 시만 느린 경로 — 실패가 잦으면 매번 이중 비용

```
try:
    return np.ones(R.shape[0], dtype=bool), np.linalg.cholesky(R)
except LinAlgError:
    feasible = np.zeros(R.shape[0], dtype=bool)
    for j in range(R.shape[0]): ...
```

