# 이전 연구(study) 데이터로 사전 GP 를 학습하고 현재 연구는 잔차를 학습(전이학습) (`warm-start-hpo-from-previous-trials`)

- 분류: `warm-start-continuation`
- 병목: `sample-efficiency`, `wallclock-eval-cost`
- 사용 저장소: 4개

다른 이름: warm_start 로 이전 fit 상태에서 이어서 탐색 + guesses 로 초기 식 주입 / 관련 과거 실험 데이터로 다중 과제 GP 를 학습하는 전이학습 어댑터(과제 선택 교차검증 포함) / 이전 시도들을 CMA-ES 표본기에 넣어 HPO 재개(warm start) / 이전 연구(study) 데이터로 사전 GP 를 학습하고 현재 연구는 잔차를 학습(전이학습)

## 사례

### [DLR-RM/CAPOF](../../analyses/DLR-RM__CAPOF.md)

- 근거: [bbo/run_bbo.py · _cmaes_optimize (CmaEsSampler(source_trials=prev_trials))](https://github.com/DLR-RM/CAPOF/blob/ed0df49f32c5d6494a8a5a886d652e7f86844be7/bbo/run_bbo.py)
- 학습에 쓰는 법: 학습 기반 HPO 가 중단되면 이전 평가를 버리지 말고 표본기 초기화에 재사용한다.
- 함정: 재개 전에 task·방법·경계 호환성 검사(validate_resume_compatibility)
- 함정: source_trials 는 Optuna 실험 기능

### [astroautomata/PySR](../../analyses/astroautomata__PySR.md)

- 근거: [pysr/sr.py · warm_start, guesses](https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/pysr/sr.py)
- 학습에 쓰는 법: 이전 실행 개체군·사람이 아는 해를 시드로 넣어 탐색 초반을 건너뛴다.
- 함정: 플러그인 런타임 상태는 fit 마다 다시 초기화

### [facebook/Ax](../../analyses/facebook__Ax.md)

- 근거: [ax/adapter/transfer_learning/adapter.py · TransferLearningAdapter](https://github.com/facebook/Ax/blob/4180d5fd07beec92575f7d051a1dc043768d9fb8/ax/adapter/transfer_learning/adapter.py), [ax/adapter/transfer_learning/task_selection_cv.py · compute_task_selection_cv](https://github.com/facebook/Ax/blob/4180d5fd07beec92575f7d051a1dc043768d9fb8/ax/adapter/transfer_learning/task_selection_cv.py)
- 학습에 쓰는 법: 비슷한 환경·모델의 지난 HPO 결과로 새 HPO 의 초기 시행을 줄인다.
- 함정: 관련 없는 과거 과제는 오히려 해로움 — 교차검증으로 과제 선택

### [google/vizier](../../analyses/google__vizier.md)

- 근거: [vizier/_src/algorithms/designers/gp/transfer_learning.py · combine_predictions_with_aux](https://github.com/google/vizier/blob/e2831ef6b072508e2943fee447198cc7dc7b57a9/vizier/_src/algorithms/designers/gp/transfer_learning.py), [vizier/_src/algorithms/designers/gp_bandit.py · VizierGPBandit._train_prior_gp](https://github.com/google/vizier/blob/e2831ef6b072508e2943fee447198cc7dc7b57a9/vizier/_src/algorithms/designers/gp_bandit.py)
- 학습에 쓰는 법: 같은 환경 계열의 과거 HPO 결과로 새 HPO 의 초기 시행을 줄인다.

