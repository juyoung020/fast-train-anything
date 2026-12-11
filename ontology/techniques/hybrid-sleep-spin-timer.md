# 주기 실행기에서 큰 대기는 sleep, 마지막 1 ms는 yield 스핀으로 정밀 주기 유지 (`hybrid-sleep-spin-timer`)

- 분류: `launch-sync`
- 병목: `tail-latency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [iamaisim/ProjectAirSim](../../analyses/iamaisim__ProjectAirSim.md)

- 근거: [core_sim/src/clock.cpp · ScheduledExecutor::SleepFor, ExecutorLoop](https://github.com/iamaisim/ProjectAirSim/blob/ae986603f3df84e3fba387fbd5c96c5a0a839163/core_sim/src/clock.cpp)
- 학습에 쓰는 법: HIL·실시간 제어 루프 페이싱. 학습 수집에는 실시간 페이싱 자체를 끄는 게 우선
- 함정: 스핀 구간이 코어 하나를 점유, 다중 환경 병렬 시 CPU 경쟁
- 함정: sleep_time_ave_는 원자적이지 않음(디버그용이라 의도)

```
const TimeNano long_sleep_thresh = 1'000'000;
if (delay_nanos >= long_sleep_thresh)
  std::this_thread::sleep_for(std::chrono::nanoseconds(delay_nanos - long_sleep_thresh));
while ((RealNanos() - start) < delay_nanos) std::this_thread::yield();
```

