# facebook/Ax

## 개요
BoTorch 위의 적응형 실험 플랫폼. HPO 를 "시행 수 × 시행 길이" 둘 다 줄이는 장치: 생성 전략(Sobol→GP BO) 자동 선택, 학습곡선 조기 종료 전략들, 조기 종료의 안전성을 과거 실험 재생으로 검사, 실험 간 전이학습.

## 속도 주장
없음.

## 기법
1. **초기 설계 규칙 (space-filling-initial-design)**: `max(min(2·d, N//5), 5)` 개 Sobol 후 BoTorch GP.
2. **백분위 조기 종료 (learning-curve-percentile-early-stopping)**: percentile_threshold(50), min_progression(10), min_curves(5), patience, normalize_progressions. 안정성 게이트판은 상위 보호 + 평평한 곡선만 중단.
3. **재생 감사 (early-stopping-replay-audit)**: replay_experiment 로 과거 실험을 다시 흘려 best_trial_vulnerable 여부와 절감 추정 — 늦게 피는 시행 보호에 직접 쓰임.
4. **전이학습 (warm-start-hpo-from-previous-trials)**: TransferLearningAdapter.

## 학습에 쓰는 법
RL 의 늦게 피는 정책을 조기 종료로 죽이지 않으려면, 켜기 전에 과거 학습 로그로 재생 감사를 돌려 임계값을 고른다.

## 출처
- https://github.com/facebook/Ax/blob/4180d5fd07beec92575f7d051a1dc043768d9fb8/ax/generation_strategy/dispatch_utils.py
- https://github.com/facebook/Ax/blob/4180d5fd07beec92575f7d051a1dc043768d9fb8/ax/early_stopping/strategies/percentile.py
- https://github.com/facebook/Ax/blob/4180d5fd07beec92575f7d051a1dc043768d9fb8/ax/early_stopping/strategies/stability_gated.py
- https://github.com/facebook/Ax/blob/4180d5fd07beec92575f7d051a1dc043768d9fb8/ax/early_stopping/experiment_replay.py
- https://github.com/facebook/Ax/blob/4180d5fd07beec92575f7d051a1dc043768d9fb8/ax/early_stopping/simulation.py
- https://github.com/facebook/Ax/blob/4180d5fd07beec92575f7d051a1dc043768d9fb8/ax/adapter/transfer_learning/adapter.py
