# 솔버·렌더·지표를 별도 스레드로, 공유메모리 제로카피 버퍼 (`render-thread-decoupling`)

- 분류: `async-pipelining`
- 병목: `host-sync`, `lock-contention`, `python-overhead`, `tail-latency`
- 사용 저장소: 2개

다른 이름: 물리 스텝과 렌더(GUI·오프스크린 카메라)를 별도 스레드로 분리, 데이터 뮤텍스 + 이진 세마포어로 프레임 요청 동기화 / 솔버·렌더·지표를 별도 스레드로, 공유메모리 제로카피 버퍼

## 사례

### [arriemeijer-creator/AeroJAX](../../analyses/arriemeijer-creator__AeroJAX.md)

- 근거: [README.md · Performance](https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/README.md), [main.py · main](https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/main.py)
- 효과: claim: 512×96 렌더 포함 ~297 FPS, 전체 진단 시 ~170 FPS; source: README.md; conditions: laptop CPU
- 학습에 쓰는 법: 학습 중 시각화·지표 계산을 학습 스레드와 분리하고 목표 FPS로 렌더 빈도 제한.
- 함정: 진단(지표) 계산이 FPS를 40 % 가까이 깎음

### [mathworks-robotics/mujoco-simulink-blockset](../../analyses/mathworks-robotics__mujoco-simulink-blockset.md)

- 근거: [src/mj.hpp · MujocoModelInstance (dMutex, cameraSync, isCameraDataNew, shouldCameraRenderNow)](https://github.com/mathworks-robotics/mujoco-simulink-blockset/blob/2a4c9a010c6ea6d2c195615989e39dd24461104f/src/mj.hpp), [src/semaphore.hpp · binarySemp](https://github.com/mathworks-robotics/mujoco-simulink-blockset/blob/2a4c9a010c6ea6d2c195615989e39dd24461104f/src/semaphore.hpp), [src/mj.cpp · MujocoModelInstance::step, MujocoGUI::loopInThread](https://github.com/mathworks-robotics/mujoco-simulink-blockset/blob/2a4c9a010c6ea6d2c195615989e39dd24461104f/src/mj.cpp)
- 학습에 쓰는 법: 시각 RL에서 물리와 렌더를 파이프라인으로 겹치되, mjData 스냅샷을 복사해 잠금 범위를 줄이는 쪽이 낫다(추정)
- 함정: 창 모드는 glfwSwapBuffers가 vsync로 막혀 렌더 주기 상한(주석에 명시)
- 함정: 렌더 스레드가 같은 mjData를 읽으므로 스텝 전체를 뮤텍스로 잠금 → 렌더가 길면 스텝 지연
- 함정: mjr_readPixels는 동기 GPU→CPU 복사(PBO 비동기 아님)

```
dMutex.lock();
for (unsigned index = 0; index < u.size(); index++) d->ctrl[index] = u[index];
mj_step(m, d);
dMutex.unlock();
```

