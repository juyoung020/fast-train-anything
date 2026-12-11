# 앞선 시간 구간 누적 잔차로 뒷구간 가중 exp(-ε ΣL_j) (인과 학습) (`causal-time-weighting`)

- 분류: `training-loop`
- 병목: `iteration-count`, `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PINNeAPPle-Labs/PINNeAPPle](../../analyses/PINNeAPPle-Labs__PINNeAPPle.md)

- 근거: [pinneapple_neural/trainer/causal.py · CausalWeightScheduler](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_neural/trainer/causal.py)
- 학습에 쓰는 법: 장기 지평 예측(월드모델·롤아웃 손실)에서 앞 시점을 먼저 맞추게 가중.

