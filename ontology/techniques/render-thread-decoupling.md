# Separate physics step and rendering (GUI, offscreen camera) into threads, sync frame requests with a data mutex + binary semaphore (`render-thread-decoupling`)

- Category: `async-pipelining`
- Bottleneck: `host-sync`, `lock-contention`, `python-overhead`, `tail-latency`
- Repositories: 2

Also known as: Separate physics steps and rendering (GUI, offscreen camera) into different threads, synchronizing frame requests with a data mutex + binary semaphore / Solver, render, and metrics on separate threads, zero-copy shared-memory buffers

## Cases

### [arriemeijer-creator/AeroJAX](../../analyses/arriemeijer-creator__AeroJAX.md)

- Evidence: [README.md · Performance](https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/README.md), [main.py · main](https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/main.py)
- Effect: claim: 512x96 ~297 FPS including render, ~170 FPS with all diagnostics; source: README.md; conditions: laptop CPU
- Use in training: Separate visualization and metric computation from the training thread and cap render frequency at a target FPS.
- Pitfalls: Diagnostics (metrics) computation cuts FPS by nearly 40%

### [mathworks-robotics/mujoco-simulink-blockset](../../analyses/mathworks-robotics__mujoco-simulink-blockset.md)

- Evidence: [src/mj.hpp · MujocoModelInstance (dMutex, cameraSync, isCameraDataNew, shouldCameraRenderNow)](https://github.com/mathworks-robotics/mujoco-simulink-blockset/blob/2a4c9a010c6ea6d2c195615989e39dd24461104f/src/mj.hpp), [src/semaphore.hpp · binarySemp](https://github.com/mathworks-robotics/mujoco-simulink-blockset/blob/2a4c9a010c6ea6d2c195615989e39dd24461104f/src/semaphore.hpp), [src/mj.cpp · MujocoModelInstance::step, MujocoGUI::loopInThread](https://github.com/mathworks-robotics/mujoco-simulink-blockset/blob/2a4c9a010c6ea6d2c195615989e39dd24461104f/src/mj.cpp)
- Use in training: In visual RL, overlap physics and rendering in a pipeline, but it is better to copy an mjData snapshot to shrink the lock scope (inferred)
- Pitfalls: In window mode glfwSwapBuffers is blocked by vsync, capping the render rate (stated in a comment)
- Pitfalls: The render thread reads the same mjData, so the whole step is locked with a mutex -> a long render delays the step
- Pitfalls: mjr_readPixels is a synchronous GPU->CPU copy (not async PBO)

```
dMutex.lock();
for (unsigned index = 0; index < u.size(); index++) d->ctrl[index] = u[index];
mj_step(m, d);
dMutex.unlock();
```

