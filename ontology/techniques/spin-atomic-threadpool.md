# Wake each work batch with one atomic sign signal (±1); main thread works then spin-waits with PAUSE; no mutex or condvar (`spin-atomic-threadpool`)

- Category: `thread-sync-reduction`
- Bottleneck: `host-sync`, `lock-contention`, `tail-latency`
- Repositories: 1

Also known as: Wake per task batch with one atomic signed signal (signal ±1); main thread also works, then waits for completion with PAUSE spin; no mutex or condvar

## Cases

### [google-deepmind/mujoco](../../analyses/google-deepmind__mujoco.md)

- Evidence: [src/engine/engine_thread.cc · ThreadPoolContext::Dispatch](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/src/engine/engine_thread.cc), [src/engine/engine_thread.cc · ThreadPoolContext::Worker](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/src/engine/engine_thread.cc)
- Use in training: Bring wake/wait cost below μs in CPU sims with short repeated parallel sections each step
- Pitfalls: Spin-waiting occupies cores; counterproductive if threads > physical cores (PAUSE yields to hyperthread)
- Pitfalls: Old user_threadpool.cc used a mutex+condition_variable queue (user-facing); engine internals use this scheme

```
signal_.store(-signal_.load(relaxed), release); signal_.notify_all();
RunTasks(0);                                  // main thread also works
while (ndone_.load(acquire) < nthread) CpuPause();   // _mm_pause / yield
// worker: signal_.wait(status, acquire); RunTasks(id); ndone_.fetch_add(1, release);
```

