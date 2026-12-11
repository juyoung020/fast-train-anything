# VecNormalize 관측·보상 정규화 통계를 저장·재로드(평가·재개 일관성) (`vecnormalize-stats-persist`)

- 분류: `training-loop`
- 병목: `correctness-risk`
- 사용 저장소: 1개

## 사례

### [DLR-RM/rl-baselines3-zoo](../../analyses/DLR-RM__rl-baselines3-zoo.md)

- 근거: [rl_zoo3/exp_manager.py · _maybe_normalize / SaveVecNormalizeCallback](https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/rl_zoo3/exp_manager.py)
- 학습에 쓰는 법: 정규화 통계를 모델과 함께 저장하지 않으면 재개·평가 결과가 달라진다.
- 함정: 평가 환경에서는 통계 갱신을 꺼야 함

