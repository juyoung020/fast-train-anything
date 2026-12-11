# 잡음 많은 시간 대신 결정적 카운트(할당 수 등) 예산을 회귀 판정 기준으로 (`exact-count-budget-guard`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [anomalyco/rune](../../analyses/anomalyco__rune.md)

- 근거: [perf/streaming-commit.md · --check budget](https://github.com/anomalyco/rune/blob/4262ca1a28ff4dc247810d8b9ba00a9789755459/perf/streaming-commit.md)
- 효과: claim: 169 → 118 allocations/commit, apply 0 할당; source: perf/streaming-commit.md; conditions: streaming_commit_bench --check
- 학습에 쓰는 법: 학습 루프의 커널 launch 수·호스트 동기화 수·할당 수·재컴파일 수를 세서 CI에서 정확히 비교한다(시간보다 결정적).

```
Timing alone is not the acceptance criterion; the exact-count regression guard is.
```

