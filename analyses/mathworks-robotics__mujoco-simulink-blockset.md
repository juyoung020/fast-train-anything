# mathworks-robotics/mujoco-simulink-blockset analysis (relevance: partial)
A C++ wrapper that wraps MuJoCo as a Simulink S-function (commit `2a4c9a0`). No speed claims.

## Techniques
- **Render thread separation** `src/mj.hpp`, `src/mj.cpp::step/loopInThread`, `src/semaphore.hpp::binarySemp`: the physics step (main) and GUI and offscreen RGB-D rendering (background) are synchronized with a mutex and semaphore. Pitfalls: locking the whole step, vsync blocking, synchronous `mjr_readPixels`.

## Anti-patterns
A lock per sensor + vector allocation (`getSensor`).

## Sources
- https://github.com/mathworks-robotics/mujoco-simulink-blockset/blob/2a4c9a010c6ea6d2c195615989e39dd24461104f/src/mj.cpp
- https://github.com/mathworks-robotics/mujoco-simulink-blockset/blob/2a4c9a010c6ea6d2c195615989e39dd24461104f/src/mj.hpp
- https://github.com/mathworks-robotics/mujoco-simulink-blockset/blob/2a4c9a010c6ea6d2c195615989e39dd24461104f/src/semaphore.hpp
