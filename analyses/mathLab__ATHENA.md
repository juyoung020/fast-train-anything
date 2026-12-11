# mathLab/ATHENA

## 개요
고차원 파라미터 공간 차원 축소 라이브러리(AS, KAS, NLL, 국소 AS). 속도는 "입력 차원을 줄여 후속 대리모델·최적화를 싸게" 하는 방식.

## 속도 주장
없음.

## 기법
1. **능동 부분공간** — `subspaces.py::_build_decompose_cov_matrix`: 가중 기울기 행렬 SVD, `active.py::fit` (exact/local).
2. **무작위 SVD 자동 전환** — `_check_rsvd`: 복잡도 식 비교 + 1만 문턱.
3. **frequent directions 스케치** — `active.py::_frequent_directions`: 기울기 생성기를 dim 열 스케치로 스트리밍.
4. **부트스트랩 구간** — `_compute_bootstrap_ranges`(n_boot=100).
5. KAS: 무작위 특징 사상(`feature_map.py`) 후 AS.

학습 활용: 보상 가중치·설계 변수 HPO 의 유효 차원 축소.

## 검증·측정
- 단위 테스트(추정), 부트스트랩 구간이 자체 신뢰도 지표.

## 출처
- https://github.com/mathLab/ATHENA/blob/bfd14a1bdad66bfac8b34164ee5603bdbf74bdad/athena/subspaces.py
- https://github.com/mathLab/ATHENA/blob/bfd14a1bdad66bfac8b34164ee5603bdbf74bdad/athena/active.py
