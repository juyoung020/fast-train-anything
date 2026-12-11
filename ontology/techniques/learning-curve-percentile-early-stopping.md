# 학습곡선 백분위 조기 종료 — min_progression·min_curves 충족 후 같은 진행도에서 하위 p% 시행 중단, patience 창·상위 보호 (`learning-curve-percentile-early-stopping`)

- 분류: `hyperparameter-optimization`
- 병목: `gpu-idle`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [facebook/Ax](../../analyses/facebook__Ax.md)

- 근거: [ax/early_stopping/strategies/percentile.py · PercentileEarlyStoppingStrategy._is_harmful](https://github.com/facebook/Ax/blob/4180d5fd07beec92575f7d051a1dc043768d9fb8/ax/early_stopping/strategies/percentile.py), [ax/early_stopping/strategies/stability_gated.py · StabilityGatedEarlyStoppingStrategy](https://github.com/facebook/Ax/blob/4180d5fd07beec92575f7d051a1dc043768d9fb8/ax/early_stopping/strategies/stability_gated.py)
- 학습에 쓰는 법: RL 평가 곡선을 주기적으로 보고해 같은 스텝 기준 하위 절반 설정을 끊어 남는 GPU 를 새 시행에 준다.
- 함정: 진행도 축 정렬(_prepare_aligned_data) — 시행마다 보고 스텝이 다르면 보간해 비교
- 함정: patience 는 min_progression 이하여야 함(검사로 강제)
- 함정: 안정성 게이트판: 상위 k·최근 최고 시행은 보호하고 곡선이 평평한 것만 중단

