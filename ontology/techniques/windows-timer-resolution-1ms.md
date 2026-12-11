# 프로세스 수명 동안 timeBeginPeriod(1) 로 Windows sleep 해상도를 15.6 ms 에서 1 ms 로 (`windows-timer-resolution-1ms`)

- 분류: `thread-sync-reduction`
- 병목: `latency-bound`, `tail-latency`
- 사용 저장소: 1개

## 사례

### [onurtuncer/Hemerion](../../analyses/onurtuncer__Hemerion.md)

- 근거: [examples/common/pacing.hpp · ScopedTimerResolution](https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/examples/common/pacing.hpp)
- 학습에 쓰는 법: Windows 에서 sleep·폴링 기반 다중 프로세스 롤아웃·뷰어가 이상하게 느리면 타이머 해상도부터 확인.
- 함정: Windows 10 2004 이후엔 프로세스별 설정이라 버스에 붙은 모든 프로세스가 각자 호출해야 함.
- 함정: windows.h 대신 extern 선언으로 매크로 오염 회피.

```
active_ = (timeBeginPeriod(kPeriodMs) == 0U);  // TIMERR_NOERROR
```

