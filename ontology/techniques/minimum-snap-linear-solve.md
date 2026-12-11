# 구간 다항식(8계수) 경계조건을 선형계 A c = b 하나로 모아 최소 제곱으로 풀이 (`minimum-snap-linear-solve`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Mdhvince/UAV-Autonomous-control](../../analyses/Mdhvince__UAV-Autonomous-control.md)

- 근거: [uav_ac/planning/minimum_snap.py · MinimumSnap._generate_trajectory(method="lstsq"), _compute_spline_parameters](https://github.com/Mdhvince/UAV-Autonomous-control/blob/3c80bf022a62cb3e6eb5909a73e9d9b98ce8acfe/uav_ac/planning/minimum_snap.py)
- 학습에 쓰는 법: 참조 궤적 생성(전문가 시범·커리큘럼 목표)을 닫힌 선형계로 싸게 만든다
- 함정: 충돌 시 중간점 삽입 후 전체 재풀이(반복마다 처음부터)
- 함정: 시간 할당 고정(평균 속도 기반, 양끝 1.5배)

