# google-deepmind/mujoco_playground — MuJoCo 팀 로봇 환경 모음

## 개요
현재판은 MuJoCo Warp + PyTorch(reaf_sim의 TaskLayer/DeviceLayer). SO-101 텔레옵·sim2real 예제 포함. 옛 JAX/MJX 환경은 rss2025로 이동.

## 속도 주장
저장소에 수치 없음.

## 기법
1. **프레임워크 오버헤드 %** (`_src/benchmark.py::testspeed`): 물리만 `sim.step(decimation)` SPS와 `env.step` SPS를 각각 `wp.synchronize()`로 감싸 재고 `100*(1-env/physics)`.
2. **지속 연속 출력 버퍼**: 측정을 고정 주소 버퍼에 커밋, 부분 리셋은 리셋 env만 갱신. 하위 스텝 측정은 무복사 뷰(처리기 제자리 수정 금지).
3. **하위 스텝 명령/측정 처리기**: 지연·잡음·드롭아웃을 배치 텐서로.

## 학습에 쓰는 법
최적화 착수 전 overhead%부터 재서 물리 vs 래퍼 중 어디를 고칠지 결정. 관측 버퍼 주소 고정은 CUDA graph와 궁합.

## 출처
- https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/mujoco_playground/_src/benchmark.py
- https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/third_party/reaf_sim/docs/user_guide/device_layer.rst
