# 하이퍼파라미터 최적화를 LHS 다중 시작(n_start)·실패 시 최고 기록 복귀 (`multistart-lhs-hyperparam`)

- 분류: `warm-start-continuation`
- 병목: `ill-conditioning`, `iteration-count`, `sample-efficiency`
- 사용 저장소: 2개

다른 이름: GP ARD 하이퍼파라미터를 여러 무작위 시작점에서 배치 최적화하고 상위 몇 개를 앙상블 / 하이퍼파라미터 최적화를 LHS 다중 시작(n_start)·실패 시 최고 기록 복귀

## 사례

### [SMTorg/smt](../../analyses/SMTorg__smt.md)

- 근거: [smt/surrogate_models/krg_based/krg_based.py · KrgBased._optimize_hyperparam (use_multistart, n_start)](https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/surrogate_models/krg_based/krg_based.py), [smt/surrogate_models/krg_based/likelihood_eval.py · _update_best_iteration (Cobyla failure recovery)](https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/surrogate_models/krg_based/likelihood_eval.py)
- 학습에 쓰는 법: 비볼록 우도의 국소해를 피하려 싼 다중 시작을 쓰고, 최적화가 실패해도 최고 기록을 유지한다.
- 함정: TNC 는 노이즈 처리 미지원 → Cobyla 로 자동 전환

### [google/vizier](../../analyses/google__vizier.md)

- 근거: [vizier/_src/algorithms/designers/gp_bandit.py · VizierGPBandit (_ard_random_restarts, _ensemble_size)](https://github.com/google/vizier/blob/e2831ef6b072508e2943fee447198cc7dc7b57a9/vizier/_src/algorithms/designers/gp_bandit.py)
- 학습에 쓰는 법: 적은 시행에서 GP 가 나쁜 국소해에 빠지지 않게.
- 함정: MaxValueEntropySearch 는 앙상블과 함께 쓸 수 없음(코드 검사)

