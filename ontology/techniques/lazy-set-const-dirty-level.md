# 모델 상수 변경을 더러움 수준으로 표시해 두고 필요한 만큼만 다시 계산 (`lazy-set-const-dirty-level`)

- 분류: `preprocessing-reduction`
- 병목: `preprocessing-cost`
- 사용 저장소: 1개

다른 이름: 모델 필드 쓰기를 추적해 필요한 set_const 단계만 실행(변경 없으면 no-op)

## 사례

### [google-deepmind/mujoco_playground](../../analyses/google-deepmind__mujoco_playground.md)

- 근거: [third_party/reaf_sim/reaf/simulation/torch/_src/core/simulator.py · Simulator.set_const (SetConstLevel / flush_set_const)](https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/third_party/reaf_sim/reaf/simulation/torch/_src/core/simulator.py)
- 학습에 쓰는 법: 도메인 랜덤화로 물리 상수를 바꿀 때 파생량 재계산을 바뀐 단계만, 바뀐 경우에만.
- 함정: Warp 백엔드는 restore=False — 호출 후 forward() 필수

```
Flushes the `SetConstLevel` tracked by `model` ... and runs the matching `mj_setConst` stages
for all worlds. ... This is a no-op if no tracked model field was written since the last call.
```

