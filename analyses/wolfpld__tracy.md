# wolfpld/tracy

## 개요
나노초 해상도 계측(존)+샘플링 하이브리드 프로파일러. C/C++/Python/Fortran 직접 지원, CUDA·Vulkan·D3D12·OpenCL·Metal GPU 존, 락·메모리 할당·컨텍스트 스위치 기록.

## 속도 주장
저장소 안에는 수치 없음(매뉴얼 PDF는 릴리스 자산).

## 기법
### TSC 타임스탬프 + 보정 (`tsc-timestamp-calibrated`)
`Profiler::GetTime()`은 불변 TSC면 `__rdtsc()`(x86) / `cntvct_el0`(ARM64) / `mach_absolute_time`을 직접 읽음. `CalibrateTimer`는 200 ms sleep 전후 chrono와 비교해 ns/tick 배율, `CalibrateDelay`는 GetTime 연속 호출 50만 번의 최소 차이를 해상도로 보고. `atomic_signal_fence`로 컴파일러 재배치 차단.

### 스레드별 무잠금 큐 (`per-thread-lockfree-event-queue`)
```cpp
auto __token = tracy::GetToken();               // 스레드 로컬 생산자 토큰
auto item = __token->enqueue_begin( __magic );  // 슬롯 포인터
MemWrite( &item->zoneBegin.time, Profiler::GetTime() );
__tail.store( __magic + 1, std::memory_order_release );
```
존 진입 비용 = TSC 읽기 + 슬롯 몇 칸 memcpy + release store. 미연결이면 존 자체 생략.

### 백그라운드 LZ4 (`background-lz4-stream-compression`)
수집 스레드가 `TargetFrameSize` 프레임을 `LZ4_compress_fast_continue`로 압축, 3배 링 버퍼로 이전 프레임을 사전으로.

### GPU-CPU 시계 회귀 (`gpu-cpu-clock-regression`)
`TracyCUDA.hpp::IncrementalRegression` — CUPTI 타임스탬프와 Tracy 시계 쌍을 Welford식으로 누적, Deming 회귀 기울기·절편으로 변환. 드리프트 보정.

## 반면교사
TRACY_FIBERS면 전역 직렬 큐(락).

## 학습에 쓰는 법
C++/Rust 환경 시뮬·데이터 로더 계측에 그대로 사용(Rust 바인딩 존재), 정책 추론 GPU 구간과 한 타임라인.

## 출처
- https://github.com/wolfpld/tracy/blob/74af82a55a5a51318b57f5bc7cf32716311029c7/public/client/TracyProfiler.hpp
- https://github.com/wolfpld/tracy/blob/74af82a55a5a51318b57f5bc7cf32716311029c7/public/client/TracyProfiler.cpp
- https://github.com/wolfpld/tracy/blob/74af82a55a5a51318b57f5bc7cf32716311029c7/public/client/TracyScoped.hpp
- https://github.com/wolfpld/tracy/blob/74af82a55a5a51318b57f5bc7cf32716311029c7/public/tracy/TracyCUDA.hpp
