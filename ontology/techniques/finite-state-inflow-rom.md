# 유한상태 동적 유입(Huang–Peters)으로 후류 계산을 소수 상태 ODE 로 대체 (`finite-state-inflow-rom`)

- 분류: `model-reduction`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PsuAeroacoustics/OpenCOPTER](../../analyses/PsuAeroacoustics__OpenCOPTER.md)

- 근거: [source/opencopter/inflow/huangpeters/system.d · LAPACKE_dgetrf / cblas_dgemm 로 L^-1·M, QS 행렬 사전 계산, simple_harmonic_solution](https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/inflow/huangpeters/system.d), [source/opencopter/inflow/huangpeters/package.d · HuangPetersInflowT](https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/inflow/huangpeters/package.d)
- 학습에 쓰는 법: 로터 유입을 자유 후류 대신 유한상태 ODE 로 쓰면 RL 용 다중로터 시뮬을 실시간 이상으로 돌릴 수 있다(추정).
- 함정: 비행 조건(advance ratio, wake skew)이 바뀌면 행렬 재계산 필요

