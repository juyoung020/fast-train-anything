# Threads per bus (SPI, I2C, UART) and role instead of per module (`shared-work-queue-threads`)

- Category: `thread-sync-reduction`
- Bottleneck: `latency-bound`, `thread-oversubscription`
- Repositories: 1

Also known as: Instead of a thread per module, run WorkItems on a few shared work-queue threads per bus (SPI, I2C, UART) and role (rate_ctrl, INS, nav_and_controllers, hp/lp_default) - fewer threads, stacks and context switches

## Cases

### [nextpilot/nextpilot-flight-control](../../analyses/nextpilot__nextpilot-flight-control.md)

- Evidence: [pkgs/lib/work_queue_manager/WorkQueueManager.hpp · wq_config_t rate_ctrl / SPI0..6 / I2C0..4 / INS0..3 / hp_default / lp_default, WorkQueueFindOrCreate, device_bus_to_wq](https://github.com/nextpilot/nextpilot-flight-control/blob/d56aefb3fe260230a6b14ef57f0c4849db6e1126/pkgs/lib/work_queue_manager/WorkQueueManager.hpp), [pkgs/include/px4_platform_common/px4_work_queue/ScheduledWorkItem.hpp · ScheduledWorkItem](https://github.com/nextpilot/nextpilot-flight-control/blob/d56aefb3fe260230a6b14ef57f0c4849db6e1126/pkgs/include/px4_platform_common/px4_work_queue/ScheduledWorkItem.hpp)
- Use in training: Do not spawn a thread per task for small periodic jobs in sim and training pipelines (logging, evaluation, statistics) - put them on a few shared priority work queues to prevent oversubscription
- Pitfalls: WorkItems in the same queue run serially - a long item delays other items in the same queue
- Pitfalls: This port enlarged the rate_ctrl stack from 4096 to 4096*5 (TODO comment)

```
static constexpr wq_config_t rate_ctrl{"wq:rate_ctrl", 4096 * 5, 0}; // PX4 inner loop highest priority
static constexpr wq_config_t INS0{"wq:INS0", 6000, -14};
static constexpr wq_config_t lp_default{"wq:lp_default", 1920, -50};
```

