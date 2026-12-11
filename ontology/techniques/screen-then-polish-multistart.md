# 넓게 표본→싼 목적값만으로 선별→상위 몇 개만 기울기 하강 (`screen-then-polish-multistart`)

- 분류: `gradient-based`
- 병목: `iteration-count`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [the-dual-space/pysurrogate](../../analyses/the-dual-space__pysurrogate.md)

- 근거: [src/pysurrogate/optimizer/restart.py · Restart._setup](https://github.com/the-dual-space/pysurrogate/blob/1c8b257b2b01f0a9cd473aa3d649cbbf04b49784/src/pysurrogate/optimizer/restart.py)
- 학습에 쓰는 법: HPO 1단계는 짧은 학습(싼 평가)으로 많이 거르고 2단계에서 소수만 오래 학습한다.
- 함정: 검증 기반 early stopping 은 하나의 단조 하강 궤적에서만 의미 — 다중 시작과 섞으면 patience 가 오작동(selection.py 주석)

```
``Restart(LBFGS(), Sampling(64, LHS()), screen=8)``
f = np.asarray(self.problem.screen(cand), float)
cand = cand[np.argsort(f)[: self.screen]]
```

