# 개체 수가 임계 미만이거나 스레드 1개면 직렬 반복 (`serial-parallel-threshold`)

- 분류: `thread-sync-reduction`
- 병목: `launch-overhead`, `thread-oversubscription`
- 사용 저장소: 1개

## 사례

### [avianphysics/avian](../../analyses/avianphysics__avian.md)

- 근거: [src/utils.rs · ParallelQueryForEach::par_for_each (task_pool.thread_num() > 1 && self.count() >= min_parallel_len)](https://github.com/avianphysics/avian/blob/85e38751db4028363d02c683a8905da41f4edbaf/src/utils.rs)
- 학습에 쓰는 법: 작은 배치·가벼운 단계까지 스레드 풀에 던지지 말고 크기 기준으로 직렬 분기
- 함정: 임계값은 위치 적분 같은 가벼운 작업 기준 측정치(주석) — 무거운 작업엔 더 낮춰도 됨

