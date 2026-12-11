# 지연·잡음·드롭아웃을 하위 스텝 주파수의 명령/측정 처리기로 배치 텐서에서 적용(도메인 랜덤화를 GPU 에서) (`substep-processor-pipeline`)

- 분류: `training-loop`
- 병목: `preprocessing-cost`, `python-overhead`
- 사용 저장소: 1개

## 사례

### [google-deepmind/mujoco_playground](../../analyses/google-deepmind__mujoco_playground.md)

- 근거: [third_party/reaf_sim/docs/user_guide/device_layer.rst · Substep loop (StochasticSubstepCommands / StochasticSubstepMeasurements)](https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/third_party/reaf_sim/docs/user_guide/device_layer.rst)
- 학습에 쓰는 법: sim2real 잡음 주입을 CPU 래퍼가 아니라 배치 텐서 연산으로
- 함정: 처리기 상태는 on_substep 에서만 진행(측정 읽기 함수는 상태를 바꾸지 않는 규약)

