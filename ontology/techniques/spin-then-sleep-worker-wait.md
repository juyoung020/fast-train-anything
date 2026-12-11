# 작업 없는 스레드는 50ms 동안 상태 원자 변수를 폴링하다가 그 뒤에만 조건변수로 잠듦 (`spin-then-sleep-worker-wait`)

- 분류: `thread-sync-reduction`
- 병목: `latency-bound`, `launch-overhead`, `lock-contention`, `thread-oversubscription`
- 사용 저장소: 4개

다른 이름: 공유메모리 버스 폴링을 yield 256회 후에만 50us sleep 으로 전환 / 유휴 작업 스레드가 조건변수로 바로 잠들지 않고 원자 카운터를 40회(유지 요청 시 최대 4096회) 폴링 후 잠듦 — 병렬 for 사이 깨우기 비용 제거 / 유휴 작업자가 마이크로초 단위로 보정된 횟수만큼 SpinPause 후 훔치기 시도, 그래도 없으면 OS 블록(스핀 끄기·백오프 상한 옵션) / 작업 없는 스레드는 50ms 동안 상태 원자 변수를 폴링하다가 그 뒤에만 조건변수로 잠듦

## 사례

### [halide/Halide](../../analyses/halide__Halide.md)

- 근거: [src/runtime/thread_pool_common.h · halide_cond_with_spinning::wait / keep_awake_max_spins](https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/runtime/thread_pool_common.h)
- 학습에 쓰는 법: CPU 환경 워커 풀에서 스텝마다 parallel-for 를 열 때 짧은 스핀 대기로 깨우기 지연을 없애고, 다른 풀과 코어 경쟁 시 스핀 상한을 낮춘다
- 함정: 무한 스핀은 다른 스레드풀(PyTorch·OpenMP)의 코어를 빼앗음 — 상한을 둬야 함
- 함정: 스핀 중에는 뮤텍스를 풀어 둠(unlock → 폴링 → lock)

```
// Waking a thread costs tens of microseconds, so
// once a thread has been idle for a few milliseconds, spinning any longer saves
// at most about 1% of the idle time.
constexpr int keep_awake_max_spins = 1 << 12;
for (int spin = 0;
     spin < 40 || (spin < keep_awake_max_spins && keep_awake_held()); spin++) {
    halide_thread_yield();
```

### [kvcache-ai/ktransformers](../../analyses/kvcache-ai__ktransformers.md)

- 근거: [kt-kernel/cpu_backend/worker_pool.cpp · InNumaPool::worker_thread](https://github.com/kvcache-ai/ktransformers/blob/48c983a37f7896a4f1956c0f6a2bc5963b32232f/kt-kernel/cpu_backend/worker_pool.cpp)
- 학습에 쓰는 법: 레이어마다 짧은 CPU 작업을 반복하는 루프는 스레드를 재우지 말고 잠깐 스핀해 깨우기 지연(수십 us)을 없앤다
- 함정: 스핀 동안 코어를 태우므로 하이퍼스레드 이웃·다른 프로세스와 경합

```
} else if (status == ThreadStatus::WAITING) {
  auto duration = ...(now - start).count();
  if (duration > 50) {
    std::unique_lock<std::mutex> lock(thread_state_[thread_id].mutex);
    thread_state_[thread_id].cv.wait(lock, [&] { return ...status != ThreadStatus::WAITING; });
```

### [microsoft/onnxruntime](../../analyses/microsoft__onnxruntime.md)

- 근거: [include/onnxruntime/core/platform/EigenNonBlockingThreadPool.h · ThreadPoolTempl::ComputeSpinCount / ScaleSpinCountForBackoff / EnableSpinning / DisableSpinning](https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/include/onnxruntime/core/platform/EigenNonBlockingThreadPool.h)
- 학습에 쓰는 법: PyTorch 학습 프로세스 안에서 ORT 추론을 쓰면 ORT 스핀을 끄고 intra-op 스레드 수를 줄여 과다구독을 막는다
- 함정: 기본 스핀이 길어(약 1M 회) 다른 프레임워크와 같은 프로세스에서 쓰면 코어를 빼앗음 — 세션 옵션으로 스핀 끄기(allow_spinning=0)

```
if (spin_duration_us < 0) return 1 << 20;  // ~1M iterations (original default)
int ns_per_iter = CalibrateSpinPauseNs();
auto count = static_cast<int64_t>(spin_duration_us) * 1000 / ns_per_iter;
steal_interval_(std::max(spin_count_ / 100, 1)),
```

### [onurtuncer/Hemerion](../../analyses/onurtuncer__Hemerion.md)

- 근거: [sim/i2c_shm/src/i2c_shm_link.cpp · backoff (kSpinsBeforeSleep = 256, kBackoff = 50us)](https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/sim/i2c_shm/src/i2c_shm_link.cpp)
- 학습에 쓰는 법: CPU 환경 워커와 학습기 사이 공유메모리 핸드오프에서 응답이 us 단위일 때 짧게 스핀 후 sleep — 락·조건변수 왕복 지연 제거, 유휴 시 코어 낭비 방지.
- 함정: Windows 에선 sleep 이 스케줄러 틱(15.6 ms) 단위라 50us 백오프가 틱 하나로 늘어남(pacing.hpp 주석).
- 함정: 추정: 코어 수보다 많은 프로세스가 스핀하면 yield 구간이 서로 CPU 를 빼앗는다.

```
if (spins < kSpinsBeforeSleep) { ++spins; std::this_thread::yield(); return; }
std::this_thread::sleep_for(kBackoff);
```

