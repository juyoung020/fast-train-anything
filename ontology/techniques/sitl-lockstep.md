# Lockstep with PX4 SITL (physics waits until actuator messages arrive) (`sitl-lockstep`)

- Category: `launch-sync`
- Bottleneck: `correctness-risk`, `host-sync`
- Repositories: 1

Also known as: Lockstep with PX4 SITL (physics waits until the actuator message arrives)

## Cases

### [PegasusSimulator/PegasusSimulator](../../analyses/PegasusSimulator__PegasusSimulator.md)

- Evidence: [extensions/pegasus.simulator/pegasus/simulator/logic/backends/px4_mavlink_backend.py · enable_lockstep / recv_match(blocking=needs_to_wait_for_actuator)](https://github.com/PegasusSimulator/PegasusSimulator/blob/e13dc659686b09fffb05275988b70e5dc66983da/extensions/pegasus.simulator/pegasus/simulator/logic/backends/px4_mavlink_backend.py)
- Use in training: Ensures reproducibility when collecting training data integrated with an external autopilot (when consistency matters more than speed)
- Pitfalls: Gets determinism but sim speed is tied to SITL response speed

