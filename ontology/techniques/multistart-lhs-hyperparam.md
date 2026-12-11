# 하이퍼파라미터 최적화를 LHS 다중 시작(n_start)·실패 시 최고 기록 복귀 (`multistart-lhs-hyperparam`)

- 분류: `warm-start-continuation`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [SMTorg/smt](../../analyses/SMTorg__smt.md)

- 근거: [smt/surrogate_models/krg_based/krg_based.py · KrgBased._optimize_hyperparam (use_multistart, n_start)](https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/surrogate_models/krg_based/krg_based.py), [smt/surrogate_models/krg_based/likelihood_eval.py · _update_best_iteration (Cobyla failure recovery)](https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/surrogate_models/krg_based/likelihood_eval.py)
- 학습에 쓰는 법: 비볼록 우도의 국소해를 피하려 싼 다중 시작을 쓰고, 최적화가 실패해도 최고 기록을 유지한다.
- 함정: TNC 는 노이즈 처리 미지원 → Cobyla 로 자동 전환

