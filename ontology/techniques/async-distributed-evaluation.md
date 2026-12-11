# 평가 분산 백엔드(multiprocessing/joblib/dask/ray), 비동기형은 끝나는 대로 처리 (`async-distributed-evaluation`)

- 분류: `cpu-parallel`
- 병목: `load-imbalance`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [gfo-project/Gradient-Free-Optimizers](../../analyses/gfo-project__Gradient-Free-Optimizers.md)

- 근거: [src/gradient_free_optimizers/_distributed/_base.py · BaseDistribution](https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/src/gradient_free_optimizers/_distributed/_base.py)
- 학습에 쓰는 법: 평가 시간이 들쭉날쭉한 HPO 시도(학습 길이 상이)는 비동기 제출·완료 순 처리로 워커 유휴를 없앤다.
- 함정: 동기 배치는 가장 느린 평가를 기다림(꼬리 지연)

```
Async backends enable true asynchronous
evaluation where results are processed as they arrive, keeping all
workers busy at all times.
```

