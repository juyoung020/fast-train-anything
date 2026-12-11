# 희소 편미분 패턴(rows/cols) 사전 선언 + 중복 인덱스 제거 (`analytic-sparse-partials`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `memory-capacity`, `wallclock-eval-cost`
- 사용 저장소: 2개

다른 이름: 컴포넌트마다 해석적 편미분 + 희소 패턴(rows/cols) 선언 / 희소 편미분 패턴(rows/cols) 사전 선언 + 중복 인덱스 제거

## 사례

### [mdolab/OpenAeroStruct](../../analyses/mdolab__OpenAeroStruct.md)

- 근거: [openaerostruct/aerodynamics/eval_mtx.py · EvalVelMtx.setup (declare_partials rows/cols, duplicate_jac_entry_idx 제거)](https://github.com/mdolab/OpenAeroStruct/blob/011f43c8b79af91c1bbb50e27b0a242b8f5f1b98/openaerostruct/aerodynamics/eval_mtx.py), [openaerostruct/structures/fem.py · FEM.setup (ny×12×12 블록 강성 rows/cols 캐시, vec_size 배치) / assemble_CSC_K](https://github.com/mdolab/OpenAeroStruct/blob/011f43c8b79af91c1bbb50e27b0a242b8f5f1b98/openaerostruct/structures/fem.py)
- 학습에 쓰는 법: 미분 가능 시뮬의 야코비안을 블록 희소 COO 로 선언하면 밀집 대비 메모리·조립 비용이 준다.
- 함정: 대칭 날개에서 y 인덱스 뒤집기 등 패턴 조립이 복잡 — 테스트 필수

### [mdolab/openconcept](../../analyses/mdolab__openconcept.md)

- 근거: [openconcept/atmospherics/temperature_comp.py · compute_partials](https://github.com/mdolab/openconcept/blob/6351bf43591c7e680418d349eafbaca747baaee1/openconcept/atmospherics/temperature_comp.py), [openconcept/utilities/math/integrals.py · multistep_integrator (partials=True)](https://github.com/mdolab/openconcept/blob/6351bf43591c7e680418d349eafbaca747baaee1/openconcept/utilities/math/integrals.py)
- 학습에 쓰는 법: 미분 가능 시뮬 기반 정책 최적화에서 FD 대신 해석·희소 Jacobian으로 기울기 비용 절감
- 함정: 손 미분은 check_partials 같은 검사 없이 틀리기 쉬움

