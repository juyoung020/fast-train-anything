# 필요한 곳만 정밀화하는 적응 격자 (`adaptive-mesh-refinement`)

- 분류: `algo-selection`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [DLR-AMR/t8code](../../analyses/DLR-AMR__t8code.md)

- 근거: [src/t8_forest/t8_forest_adapt.cxx · t8_forest_adapt / t8_forest_adapt_coarsen_recursive](https://github.com/DLR-AMR/t8code/blob/4d2175a38868a7a75c6ec83460230e615d0ba47a/src/t8_forest/t8_forest_adapt.cxx)
- 효과: claim: 균일 미세 격자 대비 수 자릿수 가속(정성); source: README.md; conditions: 충격파·경계층 등 국소 현상
- 학습에 쓰는 법: 지형·장애물 거리장·유동 대리장 등 공간 필드를 학습 환경에 넣을 때 관심 영역만 세밀하게
- 함정: 2:1 균형(t8_forest_balance)과 재분할 비용이 매 적응마다 듦 — 적응 주기를 너무 짧게 잡으면 손해(추정)

