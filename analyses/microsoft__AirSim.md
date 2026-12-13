# microsoft/AirSim analysis

- Commit 1ca93f6f77e4e8a39b2b241c1fe2764da4d7dd41 / 18.7k stars / C++ / relevance: partial

## Overview
An Unreal Engine plugin + AirLib (C++ header library). Multirotor physics is its own `FastPhysicsEngine`, and PhysicsWorld updates on an asynchronous thread at a 3 ms period. Speed-up for RL training is at the level of clock scaling and turning off rendering, not GPU parallelism.

## Speed claims
No numbers. Only the ClockSpeed description.

## Techniques
1. **Clock scale / step clock**: `ScalableClock` (fast path if scale=1), `SteppableClock` (fixed step). The documentation warns that the faster it goes, the more collisions are missed.
2. **Velocity Verlet + quaternion renormalization** (`FastPhysicsEngine.hpp`).
3. **NoDisplay**: stops main-screen rendering.
4. **Collision response computed only on collision**, ground-contact lock.

## Anti-patterns
- `dt = clock()->updateSince(body.last_kinematics_time)`: dt is decided by wall-clock elapsed time → dt varies with load, not reproducible.

## Use in training
When doing RL with a game-engine-coupled simulation: fixed-dt lockstep, minimal rendering, and clock scaling only after checking physics quality. If massive parallelism is needed, split it out into lightweight dynamics outside the engine.

## Sources
- https://github.com/microsoft/AirSim/blob/1ca93f6f77e4e8a39b2b241c1fe2764da4d7dd41/AirLib/include/physics/FastPhysicsEngine.hpp
- https://github.com/microsoft/AirSim/blob/1ca93f6f77e4e8a39b2b241c1fe2764da4d7dd41/AirLib/include/common/ScalableClock.hpp
- https://github.com/microsoft/AirSim/blob/1ca93f6f77e4e8a39b2b241c1fe2764da4d7dd41/AirLib/include/physics/PhysicsWorld.hpp
- https://github.com/microsoft/AirSim/blob/1ca93f6f77e4e8a39b2b241c1fe2764da4d7dd41/docs/settings.md
