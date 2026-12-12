# 모듈별 스레드 대신 버스(SPI·I2C·UART)·역할 (`shared-work-queue-threads`)

- 분류: `thread-sync-reduction`
- 병목: `latency-bound`, `thread-oversubscription`
- 사용 저장소: 1개

다른 이름: 모듈별 스레드 대신 버스(SPI·I2C·UART)·역할(rate_ctrl·INS·nav_and_controllers·hp/lp_default)별 공유 작업 큐 스레드 몇 개에 WorkItem 을 올려 실행 - 스레드 수·스택·문맥 전환 축소

## 사례

### [nextpilot/nextpilot-flight-control](../../analyses/nextpilot__nextpilot-flight-control.md)

- 근거: [pkgs/lib/work_queue_manager/WorkQueueManager.hpp · wq_config_t rate_ctrl / SPI0..6 / I2C0..4 / INS0..3 / hp_default / lp_default, WorkQueueFindOrCreate, device_bus_to_wq](https://github.com/nextpilot/nextpilot-flight-control/blob/d56aefb3fe260230a6b14ef57f0c4849db6e1126/pkgs/lib/work_queue_manager/WorkQueueManager.hpp), [pkgs/include/px4_platform_common/px4_work_queue/ScheduledWorkItem.hpp · ScheduledWorkItem](https://github.com/nextpilot/nextpilot-flight-control/blob/d56aefb3fe260230a6b14ef57f0c4849db6e1126/pkgs/include/px4_platform_common/px4_work_queue/ScheduledWorkItem.hpp)
- 학습에 쓰는 법: 시뮬·학습 파이프라인의 소규모 주기 작업(로그·평가·통계)을 작업마다 스레드로 띄우지 말고 우선순위별 공유 작업 큐 몇 개에 올려 과다 구독 방지
- 함정: 같은 큐의 WorkItem 은 직렬 실행 - 오래 걸리는 항목이 같은 큐의 다른 항목을 지연시킴
- 함정: 이 이식판은 rate_ctrl 스택을 4096 에서 4096*5 로 키움(TODO 주석)

```
static constexpr wq_config_t rate_ctrl{"wq:rate_ctrl", 4096 * 5, 0}; // PX4 inner loop highest priority
static constexpr wq_config_t INS0{"wq:INS0", 6000, -14};
static constexpr wq_config_t lp_default{"wq:lp_default", 1920, -50};
```

