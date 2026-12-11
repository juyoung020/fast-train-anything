# 희소 자동미분 + 전진/역방향 자동 선택 (`sparse-ad-mode-selection`)

- 분류: `differentiation`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PineTreeLabs/archimedes](../../analyses/PineTreeLabs__archimedes.md)

- 근거: [src/archimedes/_core/_autodiff.py · jac](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/_core/_autodiff.py), [src/archimedes/_core/_autodiff.py · jvp](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/_core/_autodiff.py)
- 학습에 쓰는 법: 동역학 야코비안(선형화·EKF)과 손실 기울기에 맞는 AD 방향을 프레임워크에 맡기고, 대형은 jvp/vjp 로 행렬 없이 쓴다

```
# Internally, CasADi chooses between forward and reverse mode automatic
# differentiation ... few inputs and many outputs, forward mode is typically preferred.
```

