# 제약별 의존 변수(wrt)와 고정 희소 패턴으로 야코비안 조립 (`sparse-jacobian-wrt`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mdolab/pyoptsparse](../../analyses/mdolab__pyoptsparse.md)

- 근거: [pyoptsparse/pyOpt_optimization.py · Optimization.addConGroup (wrt, jac={'coo'|'csr'|'csc'}), _jac_map_coo_to_csr](https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pyOpt_optimization.py), [pyoptsparse/pyOpt_utils.py · convertToCOO / mapToCSC / scaleRows](https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pyOpt_utils.py)
- 학습에 쓰는 법: 궤적 최적화·시스템 식별처럼 제약이 일부 변수에만 의존하면 wrt 로 블록 희소를 알려 SNOPT/IPOPT 선형대수 비용을 줄인다.
- 함정: 최적화 도중 희소 패턴이 바뀌면 안 됨(docstring 경고) — 패턴 고정 전제

