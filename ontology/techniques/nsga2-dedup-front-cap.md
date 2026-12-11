# NSGA-II 에서 설계벡터 중복 제거 후 정렬 + 1전선 점유 상한(기본 0.5 N_pop)으로 다양성 붕괴 방지 (`nsga2-dedup-front-cap`)

- 분류: `multi-objective`
- 병목: `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [sandialabs/oso-airfoils](../../analyses/sandialabs__oso-airfoils.md)

- 근거: [runfiles/ga_new_generation_mpi_nsga2_v2.py · _dedup_by_design_vector, front1_cap_fraction](https://github.com/sandialabs/oso-airfoils/blob/e13e09db489caeaeabb33d84bd58042de5fea63f/runfiles/ga_new_generation_mpi_nsga2_v2.py)
- 학습에 쓰는 법: 다목적 진화 탐색(보상 항 가중 등)에서 복제 개체를 제거하고 1전선 비율을 제한해 탐색 다양성을 유지한다.
- 함정: 중복 유전자가 1전선에 쌓이면 crowding 만으로 선택되는 퇴화 — 문서에 관찰된 붕괴 사례 기록

