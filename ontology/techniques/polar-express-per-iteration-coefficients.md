# 반복마다 다른 최적 다항 계수(Polar Express)로 같은 반복 수에서 더 정확한 직교화 (`polar-express-per-iteration-coefficients`)

- 분류: `convergence-control`
- 병목: `iteration-count`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: Newton-Schulz 계수 세트 레지스트리(quintic, polar_express, cans, aol, deepseekv4)와 반복 모드(cycle·repeat_last) / 반복마다 다른 최적 다항 계수(Polar Express)로 같은 반복 수에서 더 정확한 직교화

## 사례

### [NVIDIA-NeMo/Emerging-Optimizers](../../analyses/NVIDIA-NeMo__Emerging-Optimizers.md)

- 근거: [emerging_optimizers/orthogonalized_optimizers/muon_utils.py · get_coefficient_iterator](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/orthogonalized_optimizers/muon_utils.py), [emerging_optimizers/orthogonalized_optimizers/muon_utils.py · _COEFFICIENT_SETS](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/orthogonalized_optimizers/muon_utils.py)
- 학습에 쓰는 법: 직교화 품질/반복 수 균형을 계수 선택만으로 실험.
- 함정: PolarExpress 의 1.01^차수 나눗셈을 계수에 이미 포함 — 다시 나누지 말 것
- 함정: cubic5 는 고정 5단 — steps 가 다르면 오류

### [microsoft/dion](../../analyses/microsoft__dion.md)

- 근거: [dion/polar_express.py · polar_express](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/polar_express.py), [dion/newton_schulz_triton.py · zeropower_via_newtonschulz5](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/newton_schulz_triton.py)
- 학습에 쓰는 법: Muon 계열에서 NS 반복 수를 늘리지 않고 직교화 품질을 높이거나 같은 품질로 반복을 줄인다.
- 함정: 안전계수 1.02 가 계수에 녹아 있음 — 노름 정규화에도 같은 1.02 를 써야 함
- 함정: tall 은 전치 대신 Xᵀ X 로 오른쪽 곱 — 전치 복사 제거

```
_POLAR_EXPRESS_COEFFS = [(8.1566, -22.4833, 15.8788), (4.0429, -2.8089, 0.5000), ...]
X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + epsilon)
if is_tall:   A = X.mT @ X; B = b*A + c*(A@A); X = a*X + X @ B
else:         A = X @ X.mT; B = b*A + c*(A@A); X = a*X + B @ X
```

