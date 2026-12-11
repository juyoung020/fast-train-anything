# 변형을 별도 프로세스로 교대 실행해 중앙값 비교 (`paired-alternating-ab-bench`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: 두 리비전 바이너리를 교대 순서로 쌍 실행, 워밍업 1회 버리고 중앙값·범위·부하 기록 / 변형을 별도 프로세스로 교대 실행해 중앙값 비교

## 사례

### [anomalyco/rune](../../analyses/anomalyco__rune.md)

- 근거: [scripts/bench-streaming-commit.py · module docstring "Alternate two perf-profile streaming_commit_bench binaries"](https://github.com/anomalyco/rune/blob/4262ca1a28ff4dc247810d8b9ba00a9789755459/scripts/bench-streaming-commit.py), [perf/streaming-commit.md · Paired measurements](https://github.com/anomalyco/rune/blob/4262ca1a28ff4dc247810d8b9ba00a9789755459/perf/streaming-commit.md)
- 학습에 쓰는 법: 학습 스텝 최적화 전후 비교를 같은 기계에서 교대 실행(ABAB…)으로 하고 os.getloadavg 를 같이 기록한다.
- 함정: 부하가 높은 배치는 타이밍 결론을 못 낸다. 버리지 말고 '잡음 실험'으로 남긴다.
- 함정: 중첩된 단계 시간(view, layout)을 commit 에 더하지 말 것.

```
The runner discards one warm-up per binary, alternates order in seven pairs,
records machine load and every result, and reports medians and ranges.
Time advances deterministically; the process does not sleep to pace frames.
```

### [tangency-labs/fieldcraft](../../analyses/tangency-labs__fieldcraft.md)

- 근거: [docs/manual/fluid/gpu.md · les_cost (variants run alternately as separate processes with FIELDCRAFT_LES_VARIANT)](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/docs/manual/fluid/gpu.md)
- 학습에 쓰는 법: 커널 변형 비교 시 같은 프로세스 안 순차 실행 대신 교대 프로세스로 열·캐시 편향 제거.

