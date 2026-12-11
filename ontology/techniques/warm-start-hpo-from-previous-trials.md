# 이전 시도들을 CMA-ES 표본기에 넣어 HPO 재개(warm start) (`warm-start-hpo-from-previous-trials`)

- 분류: `hyperparameter-optimization`
- 병목: `sample-efficiency`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [DLR-RM/CAPOF](../../analyses/DLR-RM__CAPOF.md)

- 근거: [bbo/run_bbo.py · _cmaes_optimize (CmaEsSampler(source_trials=prev_trials))](https://github.com/DLR-RM/CAPOF/blob/ed0df49f32c5d6494a8a5a886d652e7f86844be7/bbo/run_bbo.py)
- 학습에 쓰는 법: 학습 기반 HPO 가 중단되면 이전 평가를 버리지 말고 표본기 초기화에 재사용한다.
- 함정: 재개 전에 task·방법·경계 호환성 검사(validate_resume_compatibility)
- 함정: source_trials 는 Optuna 실험 기능

