# 이벤트를 하드웨어 카운터 수에 맞춘 그룹으로 묶어 동시 측정(비율 정확도 확보) (`perf-event-counter-groups`)

- 분류: `diagnose`
- 병목: `cache-miss`, `instruction-throughput`, `measurement-error`
- 사용 저장소: 2개

다른 이름: perf_event_open 카운터를 PMU·CPU별 그룹 리더로 묶어 한 번에 읽고 반복 수로 정규화 / 이벤트를 하드웨어 카운터 수에 맞춘 그룹으로 묶어 동시 측정(비율 정확도 확보)

## 사례

### [andikleen/pmu-tools](../../analyses/andikleen__pmu-tools.md)

- 근거: [toplev.py · split_groups](https://github.com/andikleen/pmu-tools/blob/2568760ffc9394ddaa7a71f0c39930e780cf2dca/toplev.py)
- 학습에 쓰는 법: 비율 지표(IPC, 미스율)는 분자·분모 이벤트를 같은 그룹에서 재야 한다

### [google/benchmark](../../analyses/google__benchmark.md)

- 근거: [src/perf_counters.cc · PerfCounters::Create (groups)](https://github.com/google/benchmark/blob/7440d55e581abea0a69bc29967df8b0dd9a66b97/src/perf_counters.cc), [docs/perf_counters.md · --benchmark_perf_counters](https://github.com/google/benchmark/blob/7440d55e581abea0a69bc29967df8b0dd9a66b97/docs/perf_counters.md)
- 학습에 쓰는 법: 마이크로벤치에 CYCLES·INSTRUCTIONS·캐시 미스를 붙여 IPC로 병목 종류 판정
- 함정: 그룹이 하드웨어 카운터 수를 넘으면 새 그룹 리더 생성(다중화 오차)

