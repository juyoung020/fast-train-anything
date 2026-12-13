# JacopoPan/aerial-autonomy-stack

## Overview
A drone simulation and deployment harness that bundles PX4/ArduPilot/Betaflight SITL + Gazebo Sim + ROS2 + YOLO/LiDAR odometry in Docker. `aas-gym` provides a Gymnasium environment. It is a high-fidelity, low-throughput environment, so the material is "how to lock-step deterministically with an external simulator" rather than throughput itself. relevance: partial.

## Speed claims
README: "faster-than-real-time, multi-instance": no numbers. In the code RTF=0 (as fast as possible), but there is a comment of a 15x cap.

## Techniques
1. **Paused lockstep multi_step** (paused-lockstep-multistep, new): `zeromq_bridge.cpp` `step_gazebo`: pause=true + multi_step=N, waiting for the target time on /clock.
2. **ZMQ IPC REQ/REP** (zmq-ipc-req-rep-bridge, new): REQ_RELAXED and REQ_CORRELATE, ipc:// socket.
3. **Instance-isolated parallelism** (multi-instance-isolated-sims, new): subnet and container names separated by INSTANCE.
4. **Speed-up benchmark** (speedup-benchmark-script, new): `start_here/gym_run.py`.

## Anti-patterns
- Reset = container restart + 80 s run. RL needs state snapshot restoration.

## Sources
- https://github.com/JacopoPan/aerial-autonomy-stack/blob/94a3edd012328f9181da41c08d5c2a3c097ca7e7/simulation/simulation_ws/src/zmq_bridge_cpp/src/zeromq_bridge.cpp
- https://github.com/JacopoPan/aerial-autonomy-stack/blob/94a3edd012328f9181da41c08d5c2a3c097ca7e7/aas-gym/src/aas_gym/aas_env.py
- https://github.com/JacopoPan/aerial-autonomy-stack/blob/94a3edd012328f9181da41c08d5c2a3c097ca7e7/start_here/gym_run.py
