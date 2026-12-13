# iamaisim/ProjectAirSim analysis (relevance: partial)
The successor simulation to AirSim (Unreal/Unity + C++ core_sim). Commit `ae98660`. No speed numbers.

## Techniques
1. **Steppable clock** `core_sim/src/clock.cpp::SteppableClock`: separates the external step (`ContinueForNBaseSteps`, `ContinueUntilSimTime`) from the real-time clock. Training lockstep.
2. **sleep+spin periodic executor** `ScheduledExecutor::SleepFor`: sleep until 1 ms before, then yield-spin for the rest.
3. **Swappable physics fidelity** `physics/` fast_physics (FP32 trapezoidal), JSBSim, MATLAB, nonphysics. Usable for a fidelity curriculum.
4. Collision response only on collision.

## Anti-patterns
A guard that clips speed at the speed of light hides divergence.

## Sources
- https://github.com/iamaisim/ProjectAirSim/blob/ae986603f3df84e3fba387fbd5c96c5a0a839163/core_sim/src/clock.cpp
- https://github.com/iamaisim/ProjectAirSim/blob/ae986603f3df84e3fba387fbd5c96c5a0a839163/physics/src/fast_physics.cpp
