# Dulmage-Mendelsohn·블록 삼각화로 방정식계를 강연결 성분으로 나눠 작은 블록부터 순차 풀이 (`block-triangular-decomposition`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `ill-conditioning`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Pyomo/pyomo](../../analyses/Pyomo__pyomo.md)

- 근거: [pyomo/contrib/incidence_analysis/scc_solver.py · generate_strongly_connected_components / solve_strongly_connected_components](https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/pyomo/contrib/incidence_analysis/scc_solver.py), [pyomo/contrib/incidence_analysis/triangularize.py · block_triangularize](https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/pyomo/contrib/incidence_analysis/triangularize.py)
- 학습에 쓰는 법: 큰 비선형 대수계(초기화·정상상태 계산)를 블록으로 쪼개 뉴턴 크기를 줄임

