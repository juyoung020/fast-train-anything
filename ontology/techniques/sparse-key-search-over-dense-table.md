# 조밀 (2^D+1)^3 룩업 대신 정렬 키 탐색 (`sparse-key-search-over-dense-table`)

- 분류: `memory-layout`
- 병목: `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [LuoXueling/MechFoundry](../../analyses/LuoXueling__MechFoundry.md)

- 근거: [src/warp_wrapper/core/octree_hierarchy.py · 추정: sparse hierarchical octree (PR #4)](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/octree_hierarchy.py), [src/warp_wrapper/core/condensation.py · _bsr_find_col](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/condensation.py)
- 효과: claim: 깊이 8 메쉬 생성 4–5배; source: https://github.com/LuoXueling/MechFoundry/pull/4; conditions: 비트 동일 메쉬
- 학습에 쓰는 법: 깊은 격자·옥트리에서 조밀 표를 이분 탐색 가능한 정렬 키 배열로 바꿔 메모리를 줄인다.

