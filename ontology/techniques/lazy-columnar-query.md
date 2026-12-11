# LazyFrame 로 필터·열 선택을 계획으로 쌓고 요청 시 한 번 collect (`lazy-columnar-query`)

- 분류: `data-pipeline`
- 병목: `memory-capacity`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [ImperialCollegeLondon/PyProBE](../../analyses/ImperialCollegeLondon__PyProBE.md)

- 근거: [pyprobe/filters.py · _filter_numerical / _step (lf.filter 체인)](https://github.com/ImperialCollegeLondon/PyProBE/blob/755bb00aa883f3b0cbaf3c225a975701fdcb08ca/pyprobe/filters.py), [pyprobe/cyclers/basecycler.py · get_pyprobe_dataframe (.select(importers).with_columns(event_expr()).collect())](https://github.com/ImperialCollegeLondon/PyProBE/blob/755bb00aa883f3b0cbaf3c225a975701fdcb08ca/pyprobe/cyclers/basecycler.py), [docs/source/examples/maximising-performance.ipynb · Using collect() to Optimize Multiple get() Calls](https://github.com/ImperialCollegeLondon/PyProBE/blob/755bb00aa883f3b0cbaf3c225a975701fdcb08ca/docs/source/examples/maximising-performance.ipynb)
- 학습에 쓰는 법: 오프라인 RL·대리모델 학습 데이터 전처리를 지연 질의로 짜서 필요한 열·행만 읽고 한 번에 실체화한다.
- 함정: 같은 lazy 결과에 get() 을 여러 번 부르면 계획을 매번 재실행 — 먼저 collect() 하거나 get() 한 번에 여러 열(노트북)

```
return (self._imported_dataframe.select(importers)
        .with_columns(self.event_expr())
        .collect())
```

