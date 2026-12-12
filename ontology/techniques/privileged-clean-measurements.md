# 비평가(critic)에는 잡음 없는 특권 관측을, 정책에는 잡음 관측을 분리해 공급 (`privileged-clean-measurements`)

- 분류: `training-loop`
- 병목: `sample-efficiency`
- 사용 저장소: 1개

다른 이름: 센서 잡음·지연은 DeviceLayer 프로세서에서, 비평가·보상은 처리 전 privileged 스냅샷 사용

## 사례

### [google-deepmind/mujoco_playground](../../analyses/google-deepmind__mujoco_playground.md)

- 근거: [third_party/reaf_sim/docs/user_guide/device_layer.rst · Modeling hardware imperfections & privileged critic state](https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/third_party/reaf_sim/docs/user_guide/device_layer.rst)
- 학습에 쓰는 법: 비대칭 actor-critic 에서 잡음 모델은 장치층에 두고 같은 키로 sim/real 정책 입력을 통일.

