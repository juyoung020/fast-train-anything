# 작업자를 A/B 두 팀 조건변수로 나눠 작업 수만큼만 깨우고, 세마포어 대기 작업자는 별도 채널로 분리(유휴 작업자 일괄 기상 방지) (`targeted-wakeup-no-thundering-herd`)

- 분류: `thread-sync-reduction`
- 병목: `lock-contention`, `thread-oversubscription`
- 사용 저장소: 1개

## 사례

### [halide/Halide](../../analyses/halide__Halide.md)

- 근거: [src/runtime/thread_pool_common.h · work_queue_t (a_team_size, target_a_team_size, wake_a_team, wake_b_team, wake_from_semaphore)](https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/runtime/thread_pool_common.h)
- 학습에 쓰는 법: 작은 작업이 잦은 CPU 롤아웃에서 broadcast 대신 필요한 수만 signal
- 함정: 스레드 수는 HL_NUM_THREADS 로 상한(clamp_num_threads) — 다른 라이브러리와 합쳐 코어 수 초과 금지

```
// Workers sleep on one of two condition variables, to make it
// easier to wake up the right number if a small number of tasks
// are enqueued.
// Keeping it separate lets a
// semaphore release wake exactly the workers waiting on a semaphore,
// without a thundering herd of genuinely-idle workers waking only to
```

