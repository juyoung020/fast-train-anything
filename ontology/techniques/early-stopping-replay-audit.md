# 과거 실험 데이터를 재생해 '최고 시행이 조기 종료됐을지'와 절감량을 사전 추정 (`early-stopping-replay-audit`)

- 분류: `verification`
- 병목: `correctness-risk`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [facebook/Ax](../../analyses/facebook__Ax.md)

- 근거: [ax/early_stopping/experiment_replay.py · estimate_hypothetical_early_stopping_savings](https://github.com/facebook/Ax/blob/4180d5fd07beec92575f7d051a1dc043768d9fb8/ax/early_stopping/experiment_replay.py), [ax/early_stopping/simulation.py · best_trial_vulnerable](https://github.com/facebook/Ax/blob/4180d5fd07beec92575f7d051a1dc043768d9fb8/ax/early_stopping/simulation.py)
- 학습에 쓰는 법: 조기 종료 규칙을 실제 HPO 에 켜기 전에 과거 학습 로그로 '최고 모델을 죽였을지' 검사(늦게 피는 정책 보호).
- 함정: 늦게 피는 설정(초반 부진 후 역전)을 잘라내는지 이 검사로 확인 — 위험하면 임계값 낮추기

