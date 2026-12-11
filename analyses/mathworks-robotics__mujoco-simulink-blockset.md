# mathworks-robotics/mujoco-simulink-blockset 분석 (relevance: partial)
MuJoCo를 Simulink S-function으로 감싼 C++ 래퍼(커밋 `2a4c9a0`). 속도 주장 없음.

## 기법
- **렌더 스레드 분리** `src/mj.hpp`, `src/mj.cpp::step/loopInThread`, `src/semaphore.hpp::binarySemp`: 물리 스텝(메인)과 GUI·오프스크린 RGB-D 렌더(백그라운드)를 뮤텍스·세마포어로 동기화. 함정: 스텝 전체 잠금, vsync 블로킹, 동기 `mjr_readPixels`.

## 반면교사
센서마다 잠금 + vector 할당(`getSensor`).

## 출처
- https://github.com/mathworks-robotics/mujoco-simulink-blockset/blob/2a4c9a010c6ea6d2c195615989e39dd24461104f/src/mj.cpp
- https://github.com/mathworks-robotics/mujoco-simulink-blockset/blob/2a4c9a010c6ea6d2c195615989e39dd24461104f/src/mj.hpp
- https://github.com/mathworks-robotics/mujoco-simulink-blockset/blob/2a4c9a010c6ea6d2c195615989e39dd24461104f/src/semaphore.hpp
