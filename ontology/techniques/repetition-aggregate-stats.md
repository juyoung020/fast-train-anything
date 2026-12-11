# 반복 실행(repetitions)의 평균·중앙값·표준편차·변동계수를 집계하고 집계값만 보고 옵션 (`repetition-aggregate-stats`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 1개

## 사례

### [google/benchmark](../../analyses/google__benchmark.md)

- 근거: [src/statistics.cc · StatisticsMean, StatisticsMedian, StatisticsStdDev, StatisticsCV](https://github.com/google/benchmark/blob/7440d55e581abea0a69bc29967df8b0dd9a66b97/src/statistics.cc)
- 학습에 쓰는 법: 학습 처리량 비교는 중앙값과 CV를 같이 보고, CV가 크면 결론 보류

