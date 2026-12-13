# PegasusSimulator/PegasusSimulator analysis

## Overview
Isaac Sim extension with multirotors + PX4/ArduPilot MAVLink and ROS 2 backends, sensors (IMU, GPS, barometer, magnetometer) and graphics sensors (camera, LiDAR). commit e13dc65. The purpose is rendering and SITL integration, not massively parallel training.

## Speed claims
None.

## Techniques
1. **Sensor rate decorator**: `logic/sensors/sensor.py` `Sensor.update_at_rate`: a measurement is produced only when accumulated dt ≥ the period, otherwise None. Pitfall: the accumulated value is reset to 0 (the remainder is not carried over).
2. **PX4 lockstep**: `backends/px4_mavlink_backend.py`: after the first actuator message is received, it waits with `recv_match(blocking=True)` → reproducibility, but speed is tied to SITL.

## Anti-patterns
`vehicles/multirotor.py` `update(dt)`: per-vehicle Python callbacks, `apply_force` called per rotor; not a structure for bulk simulation for training (in contrast to vectorized Isaac Lab-style code).

## Sources
- https://github.com/PegasusSimulator/PegasusSimulator/blob/e13dc659686b09fffb05275988b70e5dc66983da/extensions/pegasus.simulator/pegasus/simulator/logic/sensors/sensor.py
- https://github.com/PegasusSimulator/PegasusSimulator/blob/e13dc659686b09fffb05275988b70e5dc66983da/extensions/pegasus.simulator/pegasus/simulator/logic/backends/px4_mavlink_backend.py
- https://github.com/PegasusSimulator/PegasusSimulator/blob/e13dc659686b09fffb05275988b70e5dc66983da/extensions/pegasus.simulator/pegasus/simulator/logic/vehicles/multirotor.py
