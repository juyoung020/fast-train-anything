# 희소 편미분 패턴(rows/cols) 사전 선언 + 중복 인덱스 제거 (`declared-sparse-partials`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mdolab/OpenAeroStruct](../../analyses/mdolab__OpenAeroStruct.md)

- 근거: [openaerostruct/aerodynamics/eval_mtx.py · EvalVelMtx.setup (declare_partials rows/cols, duplicate_jac_entry_idx 제거)](https://github.com/mdolab/OpenAeroStruct/blob/011f43c8b79af91c1bbb50e27b0a242b8f5f1b98/openaerostruct/aerodynamics/eval_mtx.py), [openaerostruct/structures/fem.py · FEM.setup (ny×12×12 블록 강성 rows/cols 캐시, vec_size 배치) / assemble_CSC_K](https://github.com/mdolab/OpenAeroStruct/blob/011f43c8b79af91c1bbb50e27b0a242b8f5f1b98/openaerostruct/structures/fem.py)
- 학습에 쓰는 법: 미분 가능 시뮬의 야코비안을 블록 희소 COO 로 선언하면 밀집 대비 메모리·조립 비용이 준다.
- 함정: 대칭 날개에서 y 인덱스 뒤집기 등 패턴 조립이 복잡 — 테스트 필수

