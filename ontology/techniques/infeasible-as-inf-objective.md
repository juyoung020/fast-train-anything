# 불가능한 후보는 예외 대신 무한대 목적값으로 점수화 (`infeasible-as-inf-objective`)

- 분류: `convergence-control`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [the-dual-space/pysurrogate](../../analyses/the-dual-space__pysurrogate.md)

- 근거: [src/pysurrogate/dace/fit.py · DaceFitError](https://github.com/the-dual-space/pysurrogate/blob/1c8b257b2b01f0a9cd473aa3d649cbbf04b49784/src/pysurrogate/dace/fit.py)
- 학습에 쓰는 법: HPO 에서 발산·NaN 학습 시도는 큰 손실로 기록해 탐색이 계속되게 한다.
- 함정: 숨은 nugget 자동 증가(auto-repair)는 일부러 하지 않음 — 정칙화는 noise 로 명시

```
Raised instead of a bare ``Exception`` so theta optimizers can ``except`` it and
treat the offending theta as an infinite objective -- rejecting the step instead
of letting the failure abort the whole search. An infeasible theta should *score
badly*, not crash.
```

