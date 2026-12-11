# 바람장 모델을 W0~W3 충실도 사다리로 두고 단계별로 검증 (`surrogate-fidelity-ladder`)

- 분류: `model-reduction`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [GH-X-ST/Nausicaa](../../analyses/GH-X-ST__Nausicaa.md)

- 근거: [03_Control/04_Scenarios/env_surrogate.py · W_LAYERS = ("W0", "W1", "W2", "W3") / lru_cache](https://github.com/GH-X-ST/Nausicaa/blob/78e75e8d1c710569ac5aff081053e34d57f5d45a/03_Control/04_Scenarios/env_surrogate.py)
- 학습에 쓰는 법: 학습은 싼 저충실도 환경에서, 검증은 고충실도로 올라가며 sim-to-real 간극을 단계적으로 확인한다.

