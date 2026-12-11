# (10+n)·eps 대각 지터를 항상 더해 Cholesky 안정화 (`scaled-eps-jitter`)

- 분류: `precision`
- 병목: `ill-conditioning`, `numerical-drift`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [the-dual-space/pysurrogate](../../analyses/the-dual-space__pysurrogate.md)

- 근거: [src/pysurrogate/dace/fit.py · fit](https://github.com/the-dual-space/pysurrogate/blob/1c8b257b2b01f0a9cd473aa3d649cbbf04b49784/src/pysurrogate/dace/fit.py)
- 학습에 쓰는 법: GP 기반 HPO/대리모델 구현 시 표본 수에 비례한 지터와 조건수 검사를 넣는다.
- 함정: rcond(G)<1e-15 이면 회귀 기저가 퇴화 — 따로 검사해 예외

```
base = (10 + n_sample) * _EPS
R = R0 + np.eye(n_sample) * (base + noise)
```

