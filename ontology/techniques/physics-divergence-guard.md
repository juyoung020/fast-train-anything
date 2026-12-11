# MuJoCo 경고(발산)를 예외로 바꾸고 리셋 실패 시 재시도 (`physics-divergence-guard`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [google-deepmind/dm_control](../../analyses/google-deepmind__dm_control.md)

- 근거: [dm_control/mujoco/engine.py · Physics.check_invalid_state / suppress_physics_errors](https://github.com/google-deepmind/dm_control/blob/21a9dec6f27944d357ac10dd67188de049e6ac70/dm_control/mujoco/engine.py), [dm_control/rl/control.py · PhysicsError](https://github.com/google-deepmind/dm_control/blob/21a9dec6f27944d357ac10dd67188de049e6ac70/dm_control/rl/control.py)
- 학습에 쓰는 법: 고속화(큰 dt·FP32) 후 발산을 조용히 넘기지 말고 예외·카운트로 노출

