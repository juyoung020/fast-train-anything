# 상수 lr 그리드 스윕에서 가장 빨리 훈련셋을 '완벽히 맞춘' 시도의 스텝 수를 max_train_steps 초기값으로 (`lr-sweep-max-steps-estimate`)

- 분류: `convergence-control`
- 병목: `iteration-count`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [google-research/tuning_playbook](../../analyses/google-research__tuning_playbook.md)

- 근거: [README.md · Algorithm for picking an initial candidate for max_train_steps using a learning rate sweep](https://github.com/google-research/tuning_playbook/blob/7554a51f5d3002ba90308d39701b586f5a9b962e/README.md)
- 학습에 쓰는 법: 학습 길이를 임의로 정하지 않고 짧은 스윕 한 번으로 상한을 잡아 이후 실험 예산을 고정.
- 함정: 증강·정규화가 강하면 '완벽 적합'이 오래 걸려 스텝을 과대 추정
- 함정: lr decay 스케줄은 학습 길이와 강하게 얽혀 있어 스텝을 바꾸면 다시 맞춰야

