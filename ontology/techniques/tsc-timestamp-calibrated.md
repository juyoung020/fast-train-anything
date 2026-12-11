# 불변 TSC(rdtsc/cntvct)를 직접 읽고 시작 시 벽시계로 배율·최소 해상도 보정 (`tsc-timestamp-calibrated`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [wolfpld/tracy](../../analyses/wolfpld__tracy.md)

- 근거: [public/client/TracyProfiler.hpp · Profiler::GetTime](https://github.com/wolfpld/tracy/blob/74af82a55a5a51318b57f5bc7cf32716311029c7/public/client/TracyProfiler.hpp), [public/client/TracyProfiler.cpp · Profiler::CalibrateTimer, Profiler::CalibrateDelay](https://github.com/wolfpld/tracy/blob/74af82a55a5a51318b57f5bc7cf32716311029c7/public/client/TracyProfiler.cpp)
- 학습에 쓰는 법: CPU 쪽 환경 스텝·데이터 전처리 마이크로 계측은 chrono 대신 TSC로 수 ns 오버헤드
- 함정: 불변 TSC가 없는 CPU는 QPC/clock_gettime 폴백(느림)
- 함정: rr 같은 도구가 rdtsc를 패치하지 않도록 nopl 접두 시퀀스를 씀
- 함정: atomic_signal_fence로 컴파일러 재배치 차단

```
if( HardwareSupportsInvariantTSC() ) return int64_t( __rdtsc() );
...
std::this_thread::sleep_for( std::chrono::milliseconds( 200 ) );
m_timerMul = double( dt ) / double( dr );          // ns per tick
for( int i=0; i<Iterations * 10; i++ ) { dti = GetTime()-GetTime(); mindiff = min(...) }
```

