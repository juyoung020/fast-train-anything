# mdolab/openconcept 분석 (relevance: partial)

## 개요
전기·하이브리드·수소 항공기 개념설계 MDAO(OpenMDAO). 커밋 `6351bf4`. README: "효율의 이유는 모든 루틴에 내장된 해석적 미분"(수치 없음).

## 기법
1. **해석·희소 편미분** — 컴포넌트마다 `compute_partials` + 희소 선언. Newton 풀이·기울기 최적화 비용을 낮춘다.
2. **시간 벡터화 궤적** `utilities/math/integrals.py::simpson_cache_matrix/bdf3_cache_matrix` — 누적 적분을 상수 희소 행렬(`tri_mat`)로 만들어 임무 전체 노드를 한 번에 계산. `mission/phases.py` 에서 `Integrator(num_nodes=nn, method="simpson")`.
3. **구간 모델의 매끄러운 연결** `atmospherics/atmospherics_data.py` — 대류권/성층권 사이를 3차 다항식으로, 마스크 곱으로 분기 제거.

## 학습에 쓰는 법
궤적·시스템 식별 문제를 시간 루프 대신 적분 행렬로 쓰면 배치·미분이 단순. 대기 모델의 마스크·다항 연결은 GPU 커널에 그대로.

## 출처
- https://github.com/mdolab/openconcept/blob/6351bf43591c7e680418d349eafbaca747baaee1/openconcept/utilities/math/integrals.py
- https://github.com/mdolab/openconcept/blob/6351bf43591c7e680418d349eafbaca747baaee1/openconcept/atmospherics/atmospherics_data.py
- https://github.com/mdolab/openconcept/blob/6351bf43591c7e680418d349eafbaca747baaee1/openconcept/mission/phases.py
