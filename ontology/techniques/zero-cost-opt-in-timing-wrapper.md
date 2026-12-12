# 함수 계측 래퍼가 환경변수(QUARTO_REPORT_PERFORMANCE_METRICS) 없으면 원래 함수를 그대로 반환 (`zero-cost-opt-in-timing-wrapper`)

- 분류: `measurement`
- 병목: `measurement-error`, `python-overhead`
- 사용 저장소: 1개

다른 이름: 함수 계측 래퍼가 환경변수(QUARTO_REPORT_PERFORMANCE_METRICS) 없으면 원래 함수를 그대로 반환 - 계측 꺼짐 시 오버헤드 0, 켜면 함수별 Stats 누적

## 사례

### [quarto-dev/quarto-cli](../../analyses/quarto-dev__quarto-cli.md)

- 근거: [src/core/performance/function-times.ts · makeTimedFunction / makeTimedFunctionAsync / functionTimes](https://github.com/quarto-dev/quarto-cli/blob/3884a5a2af5e4e485c86ae6536ea93ac3cd06246/src/core/performance/function-times.ts), [src/project/target-index-cache-metrics.ts · inputTargetIndexCacheMetrics (hits / misses / invalidations)](https://github.com/quarto-dev/quarto-cli/blob/3884a5a2af5e4e485c86ae6536ea93ac3cd06246/src/project/target-index-cache-metrics.ts)
- 학습에 쓰는 법: 학습 루프 계측 훅은 꺼짐 시 원 함수를 그대로 반환하게 해 측정 코드가 기본 경로 속도를 깎지 않게
- 함정: 래핑 여부가 모듈 로드 시점 환경변수로 결정됨(실행 중 토글 불가)

```
if (env.get("QUARTO_REPORT_PERFORMANCE_METRICS") === undefined) {
  return fn;
}
```

