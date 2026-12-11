# 자전거 모델·델타 동역학, 행동 이산화기 (`closed-form-vehicle-dynamics`)

- 분류: `integrator-solver`
- 병목: `algorithmic-complexity`
- 사용 저장소: 2개

다른 이름: 동역학을 운동학 자전거 모델·델타 모델 같은 닫힌 형식 1스텝으로(충돌은 BVH 후보 + OBB) / 자전거 모델·델타 동역학, 행동 이산화기

## 사례

### [Emerge-Lab/gpudrive](../../analyses/Emerge-Lab__gpudrive.md)

- 근거: [src/dynamics.hpp · forwardKinematics, forwardBicycleModel](https://github.com/Emerge-Lab/gpudrive/blob/aa48a431ed127a37610cc2176db30ec73d0c55df/src/dynamics.hpp)
- 학습에 쓰는 법: 학습 목적에 필요한 충실도만큼만 동역학을 단순화해 스텝 비용 최소화
- 함정: 충돌 응답은 물리적이지 않음(충돌 판정만) — 과제가 허용하는 충실도 수준 선택

```
const float beta{std::atan(0.5f * tanDelta)};
const float w{v * std::cos(beta) * tanDelta / size.length};
```

### [waymo-research/waymax](../../analyses/waymo-research__waymax.md)

- 근거: [waymax/dynamics/bicycle_model.py · InvertibleBicycleModel](https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/waymax/dynamics/bicycle_model.py)
- 학습에 쓰는 법: 주행 RL 은 운동학 모델로 충분 — 스텝 비용 최소

