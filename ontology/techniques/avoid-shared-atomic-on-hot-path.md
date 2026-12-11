# 작업자 유휴 마스크(공유 캐시 라인)는 유휴↔활성 전환 때만 원자 갱신, 일하는 동안은 건드리지 않음(펌프당 2N 원자 RMW 제거) (`avoid-shared-atomic-on-hot-path`)

- 분류: `thread-sync-reduction`
- 병목: `cache-miss`, `lock-contention`
- 사용 저장소: 1개

## 사례

### [iree-org/iree](../../analyses/iree-org__iree.md)

- 근거: [runtime/src/iree/task/worker.c · iree_task_worker_pump_until_exit / iree_task_worker_mark_active](https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/runtime/src/iree/task/worker.c)
- 학습에 쓰는 법: CPU 롤아웃 워커들이 공유 카운터·플래그를 스텝마다 원자 갱신하지 않게 하고, 상태가 바뀔 때만 쓴다
- 함정: 힌트로만 쓰는 값이라 relaxed 순서 — 정확성에 필요한 값엔 쓰면 안 됨

```
// Workers only touch the shared mask on actual state
// transitions (idle→active when waking, active→idle when sleeping). While
// spinning with work, the mask is untouched — avoiding 2N atomic RMWs per
// pump cycle on the shared cache line when N workers are all active.
// The idle mask is accessed with 'relaxed' order because it's just a hint.
```

