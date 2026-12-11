# 재시도 가능한 오류만 지수 백오프로 재시도 (`async-retry-exponential-backoff`)

- 분류: `data-pipeline`
- 병목: `tail-latency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [llnl/hubcast](../../analyses/llnl__hubcast.md)

- 근거: [src/hubcast/retry.py · retry_async](https://github.com/llnl/hubcast/blob/bbf25150f59f81b0941c77c30ce250027f20d96f/src/hubcast/retry.py), [src/hubcast/clients/utils.py · with_retries](https://github.com/llnl/hubcast/blob/bbf25150f59f81b0941c77c30ce250027f20d96f/src/hubcast/clients/utils.py)
- 학습에 쓰는 법: 분산 학습·원격 평가 워커가 일시 오류(스토리지·HTTP 429)로 죽지 않게 감싸는 용도. 학습 속도 자체와는 무관.
- 함정: retry_if 로 재시도 대상을 좁히지 않으면 영구 오류도 재시도해 지연만 늘어난다.

```
RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})
delay = 2**attempt
```

