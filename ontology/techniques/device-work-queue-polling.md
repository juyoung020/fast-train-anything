# 작업자·스케줄러가 장치 메모리 큐 끝 인덱스를 ld.acquire 로 폴링 (`device-work-queue-polling`)

- 분류: `thread-sync-reduction`
- 병목: `load-imbalance`, `lock-contention`, `memory-bandwidth`
- 사용 저장소: 1개

다른 이름: 작업자·스케줄러가 장치 메모리 큐 끝 인덱스를 ld.acquire 로 폴링, 비었으면 __nanosleep(10) 으로 메모리 시스템 부하를 줄임, 대량 작업 이벤트는 방송 큐로

## 사례

### [mirage-project/mirage](../../analyses/mirage-project__mirage.md)

- 근거: [include/mirage/persistent_kernel/persistent_kernel.cuh · execute_worker / execute_scheduler (worker_queue_last_ready_task_id, sched_queues, get_rand_sched_id)](https://github.com/mirage-project/mirage/blob/12b0502caffe35a97fbb54616843bc1b644a7aff/include/mirage/persistent_kernel/persistent_kernel.cuh)
- 학습에 쓰는 법: 지속 커널 안 작업 분배는 전역 락 대신 작업자별 큐 + acquire 폴링 + 짧은 nanosleep
- 함정: 작업자마다 로컬·원격 큐 2개(다중 GPU nvshmem 이벤트 분리)
- 함정: 일반 이벤트는 무작위 스케줄러에 분산해 한 스케줄러 경합 방지

```
last_event_pos[queue_idx] = ld_acquire_gpu_u64(&config.sched_queue_last_ready_event_id[sched_id]);
// nanosleep to avoid overwhelming I/O
__nanosleep(10);
use_bcast_queue = (event_desc.event_type == EVENT_LAUNCH_MASSIVE_TASKS || ...);
```

