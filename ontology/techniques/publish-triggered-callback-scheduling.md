# Consumers register via registerCallback instead of polling topics (`publish-triggered-callback-scheduling`)

- Category: `thread-sync-reduction`
- Bottleneck: `host-sync`, `latency-bound`
- Repositories: 1

Also known as: Consumers register with registerCallback instead of polling topics - when a new IMU sample is published the EKF WorkItem is queued and runs (data arrival = execution time)

## Cases

### [nextpilot/nextpilot-flight-control](../../analyses/nextpilot__nextpilot-flight-control.md)

- Evidence: [apps/estimator/ekf2/EKF2.cpp · EKF2::Run (_vehicle_imu_sub.registerCallback / _sensor_combined_sub.registerCallback / ScheduleNow)](https://github.com/nextpilot/nextpilot-flight-control/blob/d56aefb3fe260230a6b14ef57f0c4849db6e1126/apps/estimator/ekf2/EKF2.cpp), [pkgs/lib/uORB/Subscription.hpp · Subscription](https://github.com/nextpilot/nextpilot-flight-control/blob/d56aefb3fe260230a6b14ef57f0c4849db6e1126/pkgs/lib/uORB/Subscription.hpp)
- Use in training: In producer-consumer pipelines (sim -> learner), schedule the consumer by a produced-complete event instead of consumer polling or sleep - removing idle waiting and latency
- Pitfalls: A fallback schedule is needed if callback registration fails (check _callback_registered)

```
_callback_registered = _vehicle_imu_sub.registerCallback();
...
_callback_registered = _sensor_combined_sub.registerCallback();
```

