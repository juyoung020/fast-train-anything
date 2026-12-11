# 계산 제약일 때 라운드1은 실제 길이의 ~10% 짧은 시도로 넓게, 라운드2는 좋은 점 몇 개만 실제 길이로 (`multi-round-increasing-step-tuning`)

- 분류: `hyperparameter-optimization`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [google-research/tuning_playbook](../../analyses/google-research__tuning_playbook.md)

- 근거: [README.md · Deciding how long to train when training is compute-bound](https://github.com/google-research/tuning_playbook/blob/7554a51f5d3002ba90308d39701b586f5a9b962e/README.md), [README.md · Round 1](https://github.com/google-research/tuning_playbook/blob/7554a51f5d3002ba90308d39701b586f5a9b962e/README.md)
- 학습에 쓰는 법: 공중전·카트 RL 처럼 한 시도가 몇 시간이면, 짧은 시도로 구조·보상 후보를 거르고 최종 2~3개만 길게.
- 함정: 짧은 지평 편향(short-horizon bias) — lr·decay 류는 짧은 시도 결과가 긴 시도로 잘 안 옮겨짐
- 함정: 라운드 사이 lr 스케줄을 늘릴 때 스케줄 모양 그대로 늘리는 실수 주의

