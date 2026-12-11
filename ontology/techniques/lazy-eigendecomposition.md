# O(n^3) 고유분해를 몇 세대에 한 번만 (`lazy-eigendecomposition`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [CMA-ES/pycma](../../analyses/CMA-ES__pycma.md)

- 근거: [cma/sampler.py · GaussFullSampler.update_now](https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/sampler.py), [cma/evolution_strategy.py · CMAEvolutionStrategy.__init__ (lazy_update_gap = 1/(c1+cmu)/N/10)](https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/evolution_strategy.py)
- 학습에 쓰는 법: 정책 파라미터를 CMA-ES/ES 로 직접 탐색할 때 차원 n 이 수백 이상이면 분해 주기를 학습률에 맞춰 늘려 세대당 비용을 O(n^2) 로 낮춘다.
- 함정: 간격은 학습률 c1+cmu 에 반비례로 자동 설정(updatecovwait 로 덮어씀). 너무 키우면 표본 분포가 실제 C 와 어긋남

```
if (self.count_tell < self.last_update + lazy_update_gap or
    lazy_update_gap == self.count_tell - self.last_update == 0):
    return
self._updateC()
self._decompose_C()
```

