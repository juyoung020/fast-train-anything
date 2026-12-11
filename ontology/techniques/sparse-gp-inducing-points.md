# 유도점(FITC/VFE) 희소 GP 로 O(n^3)→O(n m^2) (`sparse-gp-inducing-points`)

- 분류: `model-reduction`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [SMTorg/smt](../../analyses/SMTorg__smt.md)

- 근거: [smt/surrogate_models/sgp.py · SGP (inducing_method, n_inducing, FITC/VFE)](https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/surrogate_models/sgp.py)
- 학습에 쓰는 법: 수천 개 이상 롤아웃 표본으로 GP 대리모델을 만들 때 유도점 수 m 으로 비용을 제한한다.

