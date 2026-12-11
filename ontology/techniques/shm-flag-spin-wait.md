# 워커 완료 신호를 mp.Event 대신 공유 메모리 바이트 플래그 스핀 폴링으로(시스템 콜 제거), 65536 회마다 타임아웃·생존 검사 (`shm-flag-spin-wait`)

- 분류: `thread-sync-reduction`
- 병목: `host-sync`, `lock-contention`, `tail-latency`
- 사용 저장소: 1개

## 사례

### [pytorch/rl](../../analyses/pytorch__rl.md)

- 근거: [torchrl/envs/batched_envs.py · ParallelEnv._wait_for_workers, _shm_done_flags = mp.RawArray("b", _num_workers)](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/envs/batched_envs.py)
- 학습에 쓰는 법: 스텝당 μs 단위인 가벼운 env 를 다중 프로세스로 돌릴 때 동기화 지연이 지배하면 공유 플래그 스핀으로 바꾼다
- 함정: 스핀은 부모 코어 하나를 계속 점유 — 코어가 부족한 머신에서는 워커와 경쟁
- 함정: 파이프 경로(버퍼 없음)는 여전히 mp.Event/pipe 사용

```
# Shared-memory done flags: workers write 1 when done, parent spin-polls.
# Eliminates futex syscalls from mp.Event on the critical path.
self._shm_done_flags = mp.RawArray("b", _num_workers)
if (n_spins & 0xFFFF) == 0:  # every 65536 spins (~1ms on modern CPUs)
```

