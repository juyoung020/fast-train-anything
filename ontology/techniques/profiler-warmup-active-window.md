# 워밍업 구간(시간·이터) 뒤 짧은 활성 창만 기록, 시작 이터 반올림으로 랭크 정렬 (`profiler-warmup-active-window`)

- 분류: `measurement`
- 병목: `measurement-error`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pytorch/kineto](../../analyses/pytorch__kineto.md)

- 근거: [libkineto/src/Config.cpp · kDefaultActivitiesWarmupDurationSecs, kActivitiesWarmupIterationsKey, kProfileStartIterationRoundUpKey](https://github.com/pytorch/kineto/blob/ae1f4eb2db483b0e31952566d6b834f339501dcf/libkineto/src/Config.cpp), [libkineto/src/GenericActivityProfiler.cpp · profileWarmupDuration_ (insufficient time for warmup)](https://github.com/pytorch/kineto/blob/ae1f4eb2db483b0e31952566d6b834f339501dcf/libkineto/src/GenericActivityProfiler.cpp)
- 학습에 쓰는 법: 학습 첫 이터(컴파일·캐시 할당)를 빼고 정상 상태 몇 스텝만 기록, 다중 랭크는 같은 이터 경계에서 시작
- 함정: 워밍업 시간이 부족하면 추적을 아예 시작하지 않음(로그로만 알림)

```
constexpr milliseconds kDefaultActivitiesProfileDurationMSecs(500);
constexpr int64_t kDefaultActivitiesMaxGpuBufferSize(128 * 1024 * 1024);
constexpr seconds kDefaultActivitiesWarmupDurationSecs(5);
```

