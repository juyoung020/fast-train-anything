# 진짜 평가 전에 대리모델 위에서 alpha 토너먼트·beta 세대 선행 탐색 (`surrogate-assisted-infill`)

- 분류: `surrogate-optimization`
- 병목: `sample-efficiency`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [the-dual-space/pysamoo](../../analyses/the-dual-space__pysamoo.md)

- 근거: [src/pysamoo/algorithms/gpsaf.py · GPSAF._infill_alpha / _infill_beta](https://github.com/the-dual-space/pysamoo/blob/d7c839bcb592371398cf72693d09e2584099dda7/src/pysamoo/algorithms/gpsaf.py), [src/pysamoo/algorithms/psaf.py · PSAF._infill](https://github.com/the-dual-space/pysamoo/blob/d7c839bcb592371398cf72693d09e2584099dda7/src/pysamoo/algorithms/psaf.py)
- 효과: claim: GPSAF(NSGA2) 약 6배, PSAF(GA) 약 4배 baseline 보다 수렴(5 시드); source: tests/test_performance.py; conditions: 작은 예산, ZDT1/Ackley
- 학습에 쓰는 법: 비싼 학습 실행(HPO 시도·시뮬 평가) 전에 대리모델로 후보를 걸러 실제 실행 수를 줄인다.
- 함정: 대리모델 신뢰도(r2)가 낮으면 치환 확률을 rho_min 하한까지만 — PSAF 는 이 하한이 수렴의 핵심(psaf.py 주석)

```
# do the alpha phase based on the tournament selection based on the surrogate prediction
influenced = self._infill_alpha(influenced, error=error)
# continue running the algorithm for more generations if beta is "enabled"
trace = self._infill_beta()
```

