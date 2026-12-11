# 측정값을 지속적인 연속 출력 버퍼에 커밋해 반환 텐서 주소를 스텝·리셋 간 고정, 부분 리셋 때는 리셋된 env 측정만 갱신 (`persistent-output-buffers`)

- 분류: `postprocessing-reduction`
- 병목: `memory-roundtrip`, `postprocessing-cost`
- 사용 저장소: 1개

## 사례

### [google-deepmind/mujoco_playground](../../analyses/google-deepmind__mujoco_playground.md)

- 근거: [third_party/reaf_sim/docs/user_guide/device_layer.rst · Device lifecycle (Measurements are committed into persistent contiguous output buffers)](https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/third_party/reaf_sim/docs/user_guide/device_layer.rst), [third_party/reaf_sim/reaf/simulation/torch/_src/core/device_layer.py · DeviceLayer](https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/third_party/reaf_sim/reaf/simulation/torch/_src/core/device_layer.py)
- 학습에 쓰는 법: 주소가 고정된 관측 버퍼는 CUDA graph 캡처·정책 입력에 그대로 연결 가능, 매 스텝 텐서 할당 없음
- 함정: 하위 스텝 측정은 시뮬 상태의 무복사 뷰라 처리기가 제자리 수정하면 안 됨, 기록하려면 복사

