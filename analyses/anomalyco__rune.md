# anomalyco/rune (relevance: none, 측정 방법론만 참고)

- Rust로 만든 네이티브 UI 프레임워크다. 학습과는 무관하다. 다만 `perf/streaming-commit.md`가 측정 보고서의 모범 사례다.
  - 측정 방식: 리비전별 perf 바이너리를 **교대 순서로 7쌍** 실행한다. 바이너리마다 워밍업 1회를 버리고, 시간은 결정적으로 진행한다(sleep 없음). p50/p95의 중앙값과 범위, 기계 부하를 함께 기록한다(`scripts/bench-streaming-commit.py`).
  - 판정 기준: 시간이 아니라 **할당 수 정확 예산**(`--check`)이다. 결과는 169 → 118 할당/commit(-30.2 %), p50은 -3.2~5.7 %. 부하가 높던 배치는 결론을 못 냈다고 그대로 남겼다.
- 학습에 쓰는 법: 최적화 전후를 ABAB 교대로 측정한다. launch 수, 동기화 수, 재컴파일 수처럼 결정적인 카운트를 CI 회귀 기준으로 삼는다.
- 출처: https://github.com/anomalyco/rune/blob/4262ca1a28ff4dc247810d8b9ba00a9789755459/perf/streaming-commit.md
