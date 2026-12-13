# andrealaffly/ACSL-flightstack analysis

- Commit 8e90bea79aaec3d81aa659b01833116d90f6193d / 13 stars / BSD-3 / relevance: partial

## Overview
ROS 2 offboard flight stack from Virginia Tech ACSL. PID, MRAC, 2-layer MRAC, hybrid/funnel MRAC. The control callback runs at a fixed period with `computeControlAlgorithm`, then integrates the controller state with RK4 using boost odeint `stepper.do_step`.

## Techniques
1. **Compile-time controller selection** (`SELECTED_CONTROLLER` macro).
2. **Flat state + Eigen::Map** (`mrac.cpp`): filter states and the adaptive gain matrix are laid out with offsets in a single state_type.
3. **Per-period execution time recording** (`control_callback.cpp`).
4. Direct solution of the Lyapunov equation, MultiThreadedNode + atomic time.

## Use in training
In policy deployment and real-time loops: remove branches by compilation, flatten state, and always measure period delay.

## Sources
- https://github.com/andrealaffly/ACSL-flightstack/blob/8e90bea79aaec3d81aa659b01833116d90f6193d/src/control/control_callback.cpp
- https://github.com/andrealaffly/ACSL-flightstack/blob/8e90bea79aaec3d81aa659b01833116d90f6193d/src/control/mrac/mrac.cpp
- https://github.com/andrealaffly/ACSL-flightstack/blob/8e90bea79aaec3d81aa659b01833116d90f6193d/include/flightstack/utils/continuous_lyapunov_equation.hpp
