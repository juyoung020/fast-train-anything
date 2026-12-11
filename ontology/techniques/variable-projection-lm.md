# 변수 투영(VarPro) + Levenberg–Marquardt 로 지수 피팅 (`variable-projection-lm`)

- 분류: `gradient-based`
- 병목: `ill-conditioning`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PyDMD/PyDMD](../../analyses/PyDMD__PyDMD.md)

- 근거: [pydmd/bopdmd.py · _variable_projection (init_lambda, lamup, maxiter=30, tol=1e-6, eps_stall)](https://github.com/PyDMD/PyDMD/blob/024464ff667e4b0226f9ecbe933bc67f3fe21e81/pydmd/bopdmd.py)
- 학습에 쓰는 법: 선형 계수와 비선형 파라미터가 섞인 시스템 식별은 선형 부분을 닫힌 꼴로 제거하고 비선형 부분만 최적화한다.
- 함정: lambda 가 클수록 경사하강에 가까워짐. 정체(eps_stall) 감지로 조기 종료

