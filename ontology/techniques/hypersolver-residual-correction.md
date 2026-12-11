# 큰 스텝 수치 적분기의 국소 오차를 h^(p+1)로 정규화해 작은 신경망이 학습·보정(hypersolver) (`hypersolver-residual-correction`)

- 분류: `model-reduction`
- 병목: `iteration-count`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NeuroDiffGym/neurodiffeq](../../analyses/NeuroDiffGym__neurodiffeq.md)

- 근거: [neurodiffeq/hypersolver/hypersolver.py · Hypersolver.__init__, Hypersolver.fit](https://github.com/NeuroDiffGym/neurodiffeq/blob/df47923878f39377bd45922a0654f79849488452/neurodiffeq/hypersolver/hypersolver.py)
- 학습에 쓰는 법: RL 시뮬을 큰 dt 저차 적분 + 학습된 보정으로 바꿔 스텝당 RHS 호출을 줄인다
- 함정: 학습한 스텝 크기 h·궤적 분포 밖에서는 보정 보장 없음
- 함정: DiscreteSolution1D 보간이 이중 파이썬 루프(평가 느림)

```
R = us_no_head - us_no_tail - self.h * hstack(self.numerical_solver.step(self.func, split_columns(us_no_tail), self.ts[:-1], self.h))
self.residual = R / self.h ** (self.numerical_solver.order + 1)
```

