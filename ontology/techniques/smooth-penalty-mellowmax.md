# 부등식 제약을 mellowmax로 매끄럽게 활성화하는 선형·이차 벌칙 (`smooth-penalty-mellowmax`)

- 분류: `gradient-based`
- 병목: `ill-conditioning`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [LSDOlab/lsdo_geo](../../analyses/LSDOlab__lsdo_geo.md)

- 근거: [lsdo_geo/core/parameterization/parameterization_solver.py · ParameterizationSolver.add_inequality_constraint](https://github.com/LSDOlab/lsdo_geo/blob/a52d21599ddf41c970a4df10caaa28ed4f27bd85/lsdo_geo/core/parameterization/parameterization_solver.py)
- 학습에 쓰는 법: 학습 손실의 제약 벌칙을 ReLU 대신 매끄러운 근사로 넣어 2차 방법과 호환.
- 함정: 활성화 계수가 크면 ReLU에 가까워져 뉴턴 수렴이 나빠짐(추정)

