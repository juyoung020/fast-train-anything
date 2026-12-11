# KPLS — PLS 주성분 몇 개로 상관 길이 하이퍼파라미터 수를 d→n_comp 로 축소 (`pls-projected-kriging`)

- 분류: `model-reduction`
- 병목: `algorithmic-complexity`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [SMTorg/smt](../../analyses/SMTorg__smt.md)

- 근거: [smt/surrogate_models/kpls.py · KPLS (n_comp, eval_n_comp, Wold R 기준)](https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/surrogate_models/kpls.py), [smt/surrogate_models/krg_based/distances.py · componentwise_distance_PLS](https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/surrogate_models/krg_based/distances.py)
- 학습에 쓰는 법: 수십 차원 학습 설정·설계 변수 대리모델에서 우도 최적화 변수 수를 몇 개로 줄여 GP 학습을 빠르게 한다.
- 함정: abs_exp/squar_exp/pow_exp 상관 함수에만 사용 가능(코드 주석)
- 함정: n_comp 자동 추정(eval_n_comp) 은 추가 비용

