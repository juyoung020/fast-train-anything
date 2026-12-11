# 출력·이벤트 상태를 시뮬 중 계산하지 않고 상태만 저장, 접근할 때 계산·캐시(LazySimResult) (`lazy-postprocessing-results`)

- 분류: `postprocessing-reduction`
- 병목: `postprocessing-cost`, `python-overhead`
- 사용 저장소: 1개

## 사례

### [nasa/progpy](../../analyses/nasa__progpy.md)

- 근거: [src/progpy/sim_result.py · LazySimResult (fcn: x -> z, is_cached, clear)](https://github.com/nasa/progpy/blob/69d625fff76f554f83b43f4f3cc55d6b59eb0f0f/src/progpy/sim_result.py), [src/progpy/predictors/monte_carlo.py · outputs = LazySimResult(fcn=self.model.output, _copy=False)](https://github.com/nasa/progpy/blob/69d625fff76f554f83b43f4f3cc55d6b59eb0f0f/src/progpy/predictors/monte_carlo.py)
- 학습에 쓰는 법: 롤아웃 중 로그·지표용 관측 변환은 버퍼에 원시 상태만 쌓고 로그 시점에 계산(또는 아예 계산 안 함).
- 함정: 나중에 접근 시 계산되므로 상태가 바뀌면 clear 로 캐시를 지워야 한다.

```
inputs = SimResult(_copy=False)
states = SimResult(_copy=False)
outputs = LazySimResult(fcn=self.model.output, _copy=False)
event_states = LazySimResult(fcn=es_eqn, _copy=False)
```

