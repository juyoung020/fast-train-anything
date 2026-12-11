# 개체군 비교는 미니배치로, 명예의 전당(HoF) 순위는 전체 데이터로 (`minibatch-fitness-full-hof`)

- 분류: `data-pipeline`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [astroautomata/PySR](../../analyses/astroautomata__PySR.md)

- 근거: [pysr/sr.py · batching / batch_size](https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/pysr/sr.py), [examples/automatic_batching.py · module docstring](https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/examples/automatic_batching.py)
- 학습에 쓰는 법: 진화·탐색형 학습에서 후보 비교는 작은 무작위 배치로 싸게, 최종 채택·체크포인트 비교만 전체 평가로.
- 함정: 미니배치 잡음으로 선택이 흔들림 — 최종 선택(HoF)은 전체 데이터로 해야 함

```
batching="auto": evolves populations against a mini-batch while still ranking
the hall of fame on the full dataset. batch_size=None: full dataset at N <= 1000,
128 below 5000, 256 below 50,000, and 512 above.
```

