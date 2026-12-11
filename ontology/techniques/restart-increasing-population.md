# IPOP/BIPOP 재시작(인구 2배씩) (`restart-increasing-population`)

- 분류: `gradient-free`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [CMA-ES/pycma](../../analyses/CMA-ES__pycma.md)

- 근거: [cma/evolution_strategy.py · fmin2(restarts=, incpopsize=2, bipop=False)](https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/evolution_strategy.py)
- 효과: claim: Rastrigin 에서 보통 5번 재시작 후 전역 최적; source: cma/evolution_strategy.py; conditions: docstring 서술, 수치 측정 아님
- 학습에 쓰는 법: 다봉(multi-modal) 보상 지형의 정책/설정 탐색은 작은 인구로 빨리 수렴 시도 후 실패하면 인구를 키워 재시작한다.

```
for irun in range(1 + restarts['maxrestarts']):
    options['popsize'] = int(es.sp.popsize * incpopsize + 1/2)
```

