# 학습 입력분포 마할라노비스 거리로 신뢰도 출력 보정 (`ood-confidence-mahalanobis`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [peterdsharpe/NeuralFoil](../../analyses/peterdsharpe__NeuralFoil.md)

- 근거: [neuralfoil/main.py · _squared_mahalanobis_distance / y[:, 0] - mahalanobis 보정 → sigmoid (analysis_confidence)](https://github.com/peterdsharpe/NeuralFoil/blob/987794104fd07fc279971451ce642e9b92b93b08/neuralfoil/main.py)
- 학습에 쓰는 법: 학습된 대리 시뮬을 RL 에 쓸 때 분포 밖 상태를 신뢰도로 걸러 보상 해킹을 막는다(추정).

