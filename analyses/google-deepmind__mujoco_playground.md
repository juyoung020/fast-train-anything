# google-deepmind/mujoco_playground

## 개요
로봇 RL 환경·sim2real 데모. 현 main: PyTorch + MJWarp + rsl_rl, 환경 프레임워크는 `third_party/reaf_sim`(DeviceLayer/TaskLayer). 옛 JAX/MJX 판은 `rss2025/`. relevance: core(학습 루프와 GPU 시뮬 연결 방식).

## 속도 주장
없음.

## 기법
1. **물리 SPS vs env SPS → overhead %** (`mujoco_playground/_src/benchmark.py::testspeed`).
2. **step/forward/reset/set_const 각각 graph 캡처** + 모델 변경 콜백으로 무효화 (`reaf_sim/.../simulator.py`).
3. **마스크 리셋 graph**: 고정 주소 bool 버퍼(torch↔warp 공유, data_ptr 단언).
4. **영속 출력 버퍼 + torch.where 마스크 커밋** (`device_layer.py::_commit_output_buffers`).
5. **set_const 더티 레벨 추적**: 바뀐 단계만, 변경 없으면 no-op.
6. **privileged 측정**: 잡음은 장치층, 비평가는 깨끗한 스냅샷.
7. **TF32 + cudnn.benchmark** (`xpu.py`).
8. **inference_mode 평가 + 장치 누적**.
9. **Tracy 존(no-op 대체)**, 10. **벤치 사이 GPU 메모리 정리**.

## 출처
- https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/mujoco_playground/_src/benchmark.py
- https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/third_party/reaf_sim/reaf/simulation/torch/_src/core/simulator.py
- https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/third_party/reaf_sim/reaf/simulation/torch/_src/core/device_layer.py
- https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/third_party/reaf_sim/docs/user_guide/device_layer.rst
- https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/mujoco_playground/_src/xpu.py
