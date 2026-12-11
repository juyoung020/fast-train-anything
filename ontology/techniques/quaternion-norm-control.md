# 비단위 쿼터니언 적분용 정규화 제어 항 c_q (`quaternion-norm-control`)

- 분류: `precision`
- 병목: `numerical-drift`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [nasa/simupy-flight](../../analyses/nasa__simupy-flight.md)

- 근거: [simupy_flight/__init__.py · Vehicle 입력 [6] c_q — scaling parameter for non-unit quaternion kinematics integration](https://github.com/nasa/simupy-flight/blob/70754e6916afc206e8c0abb386d1a9c98bf8f561/simupy_flight/__init__.py), [simupy_flight/kinematics.py · c_q*q_0 - omega_Y*x1 ...](https://github.com/nasa/simupy-flight/blob/70754e6916afc206e8c0abb386d1a9c98bf8f561/simupy_flight/kinematics.py)
- 학습에 쓰는 법: 고정 스텝 FP32 적분에서 쿼터니언 노름 드리프트를 매 스텝 정규화 대신 미분방정식 항으로 억제

