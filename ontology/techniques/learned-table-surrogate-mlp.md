# 공력 계수 룩업 테이블(약 44개)을 작은 ReLU MLP 로 근사해 배치 GEMM 으로 평가 (`learned-table-surrogate-mlp`)

- 분류: `model-reduction`
- 병목: `branch-divergence`, `uncoalesced-access`
- 사용 저장소: 1개

## 사례

### [xuecy22/NeuralPlane](../../analyses/xuecy22__NeuralPlane.md)

- 근거: [envs/models/F16/hifi_F16_AeroData.py · MLP / hifi_F16 (Cx.pth, Cz.pth, Cm.pth ...)](https://github.com/xuecy22/NeuralPlane/blob/29e67605c5338d5170a3a927c47d18c125a02590/envs/models/F16/hifi_F16_AeroData.py)
- 학습에 쓰는 법: 다차원 테이블 보간(분기·불규칙 메모리 접근)을 GPU 친화적 MLP 로 바꿀 수 있으나, 궤적 대조 검증을 반드시 함께.
- 함정: 검증은 테이블 대비 R² 만(test_model.py) — 궤적 수준 대조 없음
- 함정: 표 범위 밖 외삽 동작이 원 테이블과 다름(추정)

```
for hidden in hidden_list:
    layers.append(nn.Linear(lastv, hidden))
    layers.append(nn.ReLU())
```

