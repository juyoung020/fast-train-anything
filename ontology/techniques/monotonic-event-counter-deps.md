# 작업 완료 시 이벤트 카운터를 atom.add.release 로 올리고 '카운터+1 == 트리거 수 × 반복 번호'일 때만 다음 작업을 큐에 넣음 (`monotonic-event-counter-deps`)

- 분류: `thread-sync-reduction`
- 병목: `host-sync`, `launch-overhead`, `lock-contention`
- 사용 저장소: 1개

다른 이름: 작업 완료 시 이벤트 카운터를 atom.add.release 로 올리고 '카운터+1 == 트리거 수 × 반복 번호'일 때만 다음 작업을 큐에 넣음 — 카운터를 리셋하지 않아 반복 간 리셋 동기화 불필요

## 사례

### [mirage-project/mirage](../../analyses/mirage-project__mirage.md)

- 근거: [include/mirage/persistent_kernel/persistent_kernel.cuh · execute_worker (Trigger event)](https://github.com/mirage-project/mirage/blob/12b0502caffe35a97fbb54616843bc1b644a7aff/include/mirage/persistent_kernel/persistent_kernel.cuh)
- 학습에 쓰는 법: GPU 상주 루프(여러 스텝)를 지속 커널로 만들 때 단계 간 장벽을 반복 번호 기반 단조 카운터로 대체
- 함정: 카운터는 64비트 — 반복 수 × 트리거 수가 넘치지 않게
- 함정: 소비 측은 ld.acquire 로 읽어야 생산자 쓰기가 보임

```
EventCounter count = atom_add_release_gpu_u64(&config.all_event_counters[event_index], 1);
int num_triggers = config.all_event_num_triggers[event_index];
if ((count + 1) == static_cast<EventCounter>(num_triggers) *
                   get_task_iteration_num(task_ids[queue_pos])) {
  // Refresh the event counter  (리셋 코드는 주석 처리됨)
```

