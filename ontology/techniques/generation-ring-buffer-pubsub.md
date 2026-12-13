# Keep topic data in a power-of-two ring buffer with write position from an atomic generation counter (fetch_add) (`generation-ring-buffer-pubsub`)

- Category: `thread-sync-reduction`
- Bottleneck: `lock-contention`, `memory-roundtrip`
- Repositories: 1

Also known as: Keep topic data in a power-of-two ring buffer, decide the write position with an atomic generation number (fetch_add), subscribers compare against the last generation to detect new data or misses, and skip to the oldest valid generation if they fall behind

## Cases

### [nextpilot/nextpilot-flight-control](../../analyses/nextpilot__nextpilot-flight-control.md)

- Evidence: [pkgs/lib/uORB/DeviceNode.cpp · DeviceNode::write (_generation.fetch_add) / DeviceNode::copy / update_queue_size (round_pow_of_two_8)](https://github.com/nextpilot/nextpilot-flight-control/blob/d56aefb3fe260230a6b14ef57f0c4849db6e1126/pkgs/lib/uORB/DeviceNode.cpp), [apps/estimator/ekf2/EKF2.cpp · get_last_generation comparison -> perf_count(_msg_missed_imu_perf)](https://github.com/nextpilot/nextpilot-flight-control/blob/d56aefb3fe260230a6b14ef57f0c4849db6e1126/apps/estimator/ekf2/EKF2.cpp)
- Use in training: Make the rollout -> learner handoff buffer a generation-numbered ring buffer so the consumer can count misses (drops) and skip to the latest when it falls behind
- Pitfalls: Writes are protected with rt_enter_critical (scheduler lock) but the reader-side ATOMIC_ENTER/LEAVE is commented out - large messages can be overwritten mid-read (torn read) (inferred)
- Pitfalls: Queue size capped at 255, rounded up to a power of two

```
unsigned generation = _generation.fetch_add(1);
rt_enter_critical();
rt_memcpy(_data + (_meta->o_size * (generation % _queue_size)), data, _meta->o_size);
```

