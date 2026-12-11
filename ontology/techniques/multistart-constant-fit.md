# 상수 최적화를 원래 값 1회 + 무작위 재시작 여러 번, 최고 점수 채택 (`multistart-constant-fit`)

- 분류: `gradient-based`
- 병목: `ill-conditioning`, `iteration-count`
- 사용 저장소: 1개

## 사례

### [nasa/pysips](../../analyses/nasa__pysips.md)

- 근거: [pysips/laplace_nmll.py · LaplaceNmll.__call__](https://github.com/nasa/pysips/blob/6fb2fc66ba03c791b3aae12076f4a7efcd087a46/pysips/laplace_nmll.py)
- 학습에 쓰는 법: 비볼록 파라미터 적합(시스템 식별·보상 모델)에서 웜스타트 1회 + 소수 무작위 재시작으로 국소해 위험을 낮춘다.
- 함정: 첫 시도는 현재 상수(웜스타트)라서 재시작 1이면 순수 웜스타트, 재시작 비용은 선형 증가

```
expr.fit(self._x, self._y)
best_nmll = expr.score(self._x, self._y, kind="laplace_nmll")
for _ in range(self._opt_restarts - 1):
    expr.constants = tuple(np.random.uniform(lo, hi, size=n_consts))
    expr.fit(...)
```

