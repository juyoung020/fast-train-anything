# 거울 대칭 입력을 함께 추론해 평균 — 불변량을 구조적으로 강제 (`symmetry-averaged-inference`)

- 분류: `model-reduction`
- 병목: `correctness-risk`, `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [peterdsharpe/NeuralFoil](../../analyses/peterdsharpe__NeuralFoil.md)

- 근거: [neuralfoil/main.py · x_flipped / y_unflipped / y_fused = (y + y_unflipped) / 2](https://github.com/peterdsharpe/NeuralFoil/blob/987794104fd07fc279971451ce642e9b92b93b08/neuralfoil/main.py)
- 학습에 쓰는 법: 대칭인 물리(좌우·상하 반전)를 쓰는 대리모델·정책은 반전 입력 결과를 평균해 대칭을 정확히 만족시킨다.
- 함정: 추론 비용 2배

```
x_flipped[:, :8] = x[:, 8:16] * -1   # 위아래 CST 교환·부호 반전
x_flipped[:, 18] = -1 * x[:, 18]     # sin(2a)
y_unflipped[:, 1] = y_flipped[:, 1] * -1  # CL
y_fused = (y + y_unflipped) / 2
```

