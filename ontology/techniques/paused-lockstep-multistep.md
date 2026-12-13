# Keep the sim paused and advance N physics steps via WorldControl multi_step per RL step (`paused-lockstep-multistep`)

- Category: `training-loop`
- Bottleneck: `correctness-risk`, `tail-latency`
- Repositories: 1

## Cases

### [JacopoPan/aerial-autonomy-stack](../../analyses/JacopoPan__aerial-autonomy-stack.md)

- Evidence: [simulation/simulation_ws/src/zmq_bridge_cpp/src/zeromq_bridge.cpp · ZMQBridge::step_gazebo](https://github.com/JacopoPan/aerial-autonomy-stack/blob/94a3edd012328f9181da41c08d5c2a3c097ca7e7/simulation/simulation_ws/src/zmq_bridge_cpp/src/zeromq_bridge.cpp), [aas-gym/src/aas_gym/aas_env.py · AASEnv.__init__ (START_AS_PAUSED, RTF=0.0)](https://github.com/JacopoPan/aerial-autonomy-stack/blob/94a3edd012328f9181da41c08d5c2a3c097ca7e7/aas-gym/src/aas_gym/aas_env.py)
- Use in training: Get deterministic step boundaries even in high-fidelity envs with autopilot SITL, guaranteeing RL action-observation alignment.
- Pitfalls: Betaflight SITL is not lockstepped with Gazebo, so it is rejected (aas_env.py ValueError)
- Pitfalls: waits for the target sim time via /clock callback + condition_variable - step completion judged by time
- Pitfalls: even with RTF=0, simulation.yml caps at 15x (comment)

```
gz::msgs::WorldControl req;
req.set_pause(true);
req.set_multi_step(static_cast<unsigned int>(step_size_));
...
target_time = current_sim_time_ + (step_size_ * physics_dt_) - 0.0001;
```

