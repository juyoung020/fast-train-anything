# 깨어난 작업자가 원하는 깨우기 수(desired_wake)의 일부를 가져가 다른 유휴 작업자를 연쇄로 깨움(한 스레드가 N개를 깨우는 직렬 지연 제거) (`wake-tree-relay`)

- 분류: `thread-sync-reduction`
- 병목: `latency-bound`, `thread-oversubscription`
- 사용 저장소: 1개

## 사례

### [iree-org/iree](../../analyses/iree-org__iree.md)

- 근거: [runtime/src/iree/task/worker.c · iree_task_worker_relay_wake](https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/runtime/src/iree/task/worker.c)
- 학습에 쓰는 법: 많은 CPU 워커를 동시에 깨워야 하는 동기 롤아웃에서 깨우기를 나무 모양으로 분산
- 함정: 대기 토큰(prepare_wait)으로 확인-잠듦 사이 경쟁을 막아야 작업 유실이 없다

```
// Propagate the wake tree: claim a share of desired_wake and wake
// additional idle workers before we start draining. This runs every
// iteration (not just on wake) since new work may arrive while draining.
```

