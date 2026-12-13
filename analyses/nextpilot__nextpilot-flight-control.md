# nextpilot/nextpilot-flight-control

## Overview
An RT-Thread port (C/C++) of the PX4 flight stack. Not a training tool, but the thread and synchronization reduction structure (shared work queue, callback on publish, generation-number ring buffer) and the generated EKF code are useful for designing simulation and training pipelines, so partial.

## Speed claims
None (only operation counts in generated-code comments, e.g., ComputeAirspeedHAndK 256 ops).

## Techniques
1. **Shared work-queue threads** (`pkgs/lib/work_queue_manager/WorkQueueManager.hpp`): WorkItems in a few queues per bus and role.
2. **Callback scheduling on publish** (`apps/estimator/ekf2/EKF2.cpp` registerCallback): IMU arrival = EKF run.
3. **Generation-number ring-buffer pub/sub** (`pkgs/lib/uORB/DeviceNode.cpp`): fetch_add generation, power-of-two queue, drop instrumentation.
4. **symforce-generated EKF** (`apps/estimator/ekf2/EKF/python/ekf_derivation/generated/*.h`).

## Verification and measurement
EKF2 unit tests + sensor_simulator, perf counters (number of IMU drops).

## Anti-patterns
The uORB read-atomic section is commented out (estimated: risk of torn reads).

## Sources
- https://github.com/nextpilot/nextpilot-flight-control/blob/d56aefb3fe260230a6b14ef57f0c4849db6e1126/pkgs/lib/work_queue_manager/WorkQueueManager.hpp
- https://github.com/nextpilot/nextpilot-flight-control/blob/d56aefb3fe260230a6b14ef57f0c4849db6e1126/apps/estimator/ekf2/EKF2.cpp
- https://github.com/nextpilot/nextpilot-flight-control/blob/d56aefb3fe260230a6b14ef57f0c4849db6e1126/pkgs/lib/uORB/DeviceNode.cpp
- https://github.com/nextpilot/nextpilot-flight-control/blob/d56aefb3fe260230a6b14ef57f0c4849db6e1126/apps/estimator/ekf2/EKF/python/ekf_derivation/generated/compute_airspeed_h_and_k.h
