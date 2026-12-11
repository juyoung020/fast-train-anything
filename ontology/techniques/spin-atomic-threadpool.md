# 작업 배치마다 원자 부호 신호(signal ±1) 하나로 깨우고, 메인 스레드도 일하다가 PAUSE 스핀으로 완료 대기 — 뮤텍스·조건변수 없음 (`spin-atomic-threadpool`)

- 분류: `thread-sync-reduction`
- 병목: `host-sync`, `lock-contention`, `tail-latency`
- 사용 저장소: 1개

## 사례

### [google-deepmind/mujoco](../../analyses/google-deepmind__mujoco.md)

- 근거: [src/engine/engine_thread.cc · ThreadPoolContext::Dispatch](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/src/engine/engine_thread.cc), [src/engine/engine_thread.cc · ThreadPoolContext::Worker](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/src/engine/engine_thread.cc)
- 학습에 쓰는 법: 스텝마다 짧은 병렬 구간이 반복되는 CPU 시뮬에서 깨우기·대기 비용을 μs 아래로
- 함정: 스핀 대기는 코어를 점유 — 스레드 수 > 물리 코어면 역효과(PAUSE 로 하이퍼스레드 양보)
- 함정: 예전 user_threadpool.cc 는 mutex+condition_variable 큐 방식(사용자용), 엔진 내부는 이 방식

```
signal_.store(-signal_.load(relaxed), release); signal_.notify_all();
RunTasks(0);                                  // 메인 스레드도 작업
while (ndone_.load(acquire) < nthread) CpuPause();   // _mm_pause / yield
// worker: signal_.wait(status, acquire); RunTasks(id); ndone_.fetch_add(1, release);
```

