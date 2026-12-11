# O(n³) 대리모델 적합을 막기 위해 아카이브를 LHS 중심 군집으로 n_max_doe 개만 사용 (`surrogate-archive-cap-clustering`)

- 분류: `surrogate-optimization`
- 병목: `algorithmic-complexity`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [the-dual-space/pysamoo](../../analyses/the-dual-space__pysamoo.md)

- 근거: [src/pysamoo/algorithms/gpsaf.py · GPSAF._doe](https://github.com/the-dual-space/pysamoo/blob/d7c839bcb592371398cf72693d09e2584099dda7/src/pysamoo/algorithms/gpsaf.py)
- 효과: claim: 아카이브 2배 → 적합비용 ~8배(O(n³))를 상한으로 묶음; source: docs/PERFORMANCE.md; conditions: Kriging
- 학습에 쓰는 법: GP 기반 HPO 가 길어지면 관측 수를 군집 대표+현재 최선으로 상한을 둬 반복당 비용을 고정한다.
- 함정: LHS 에 run 의 Generator 를 넘기지 않아 n_max_doe 초과 후에만 재현 불가였던 버그(주석)

```
if len(doe) > n_max_doe:
    center = LHS().do(self.problem, n_max_doe, random_state=self.random_state).get("X")
    A = cdist(doe.get("X"), center).argmin(axis=1)
    ... s = self.random_state.choice(c)
    doe = Population.merge(doe, self.algorithm.pop)  # 현 개체군·최적해는 항상 포함
```

