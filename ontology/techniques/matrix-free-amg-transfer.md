# AMG V-cycle 에서 전이 연산자 P/R 을 만들지 않고 응집별 축소/방송(1/sqrt(w)), 거친 A 만 Int32 CSR 로 (`matrix-free-amg-transfer`)

- 분류: `linear-algebra`
- 병목: `memory-bandwidth`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mberto79/XCALibre.jl](../../analyses/mberto79__XCALibre.jl.md)

- 근거: [src/Solve/AMG/7_AMG_matrix_free_hierarchy.jl · aggregate_permutation, _amg_index_type](https://github.com/mberto79/XCALibre.jl/blob/e22f1a32f6fcf8812041c7fd0b5d740a855e6c45/src/Solve/AMG/7_AMG_matrix_free_hierarchy.jl), [src/Solve/AMG/8_AMG_matrix_free_refresh.jl · 계층 갱신](https://github.com/mberto79/XCALibre.jl/blob/e22f1a32f6fcf8812041c7fd0b5d740a855e6c45/src/Solve/AMG/8_AMG_matrix_free_refresh.jl)
- 학습에 쓰는 법: 압력 포아송 같은 반복 풀이에 행렬 없는 AMG 를 써서 GPU 메모리와 대역폭을 아낀다.
- 함정: 응집 셀을 연속 블록으로 순열(counting sort)해야 축소가 연속 메모리

```
# Full-hierarchy matrix-free V-cycle: P_l/R_l never materialized (per-aggregate reduce/broadcast with
# 1/sqrt(w)); only coarse operators A_l stay materialized (Galerkin RAP, permuted, Int32 indices).
_amg_index_type(n::Integer) = n <= typemax(Int32) ? Int32 : Int64
```

