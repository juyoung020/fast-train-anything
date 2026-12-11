# 이산 adjoint 로 형상·운용 변수 기울기, 복소 단계 결과와 대조 (`adjoint-gradient`)

- 분류: `gradient-based`
- 병목: `algorithmic-complexity`, `wallclock-eval-cost`
- 사용 저장소: 2개

다른 이름: 설계 변수 수와 무관한 비용의 이산 수반 기울기 / 이산 adjoint 로 형상·운용 변수 기울기, 복소 단계 결과와 대조

## 사례

### [OpenVSP/OpenVSP](../../analyses/OpenVSP__OpenVSP.md)

- 근거: [src/vsp_aero/Solver/AdjointGradient.C · ADJOINT_GRADIENT](https://github.com/OpenVSP/OpenVSP/blob/db456f703b28991c9fe269a393a297ef12c030aa/src/vsp_aero/Solver/AdjointGradient.C), [src/vsp_aero/TestCases/Rotor/TestResults/compare.complex.gnuplot · prop.gradient vs prop.complex.gradient](https://github.com/OpenVSP/OpenVSP/blob/db456f703b28991c9fe269a393a297ef12c030aa/src/vsp_aero/TestCases/Rotor/TestResults/compare.complex.gnuplot)
- 학습에 쓰는 법: 설계 변수 많은 공력 최적화에서 변수 수와 무관한 비용으로 기울기를 얻는다.
- 함정: adjoint GMRES 도 별도 수렴 계수(AdjointGMRESConvergenceFactor_)

### [mdolab/dafoam](../../analyses/mdolab__dafoam.md)

- 근거: [src/adjoint/DASolver/DASolver.C · calcdRdWT, adjoint KSP solve](https://github.com/mdolab/dafoam/blob/0f9cd395cf822b5b2f03de26f21fbb488d1aea18/src/adjoint/DASolver/DASolver.C)
- 학습에 쓰는 법: 형상·제어 파라미터가 수천 개인 설계 최적화는 유한차분 대신 수반 1회로 전체 기울기를 얻어 SNOPT/IPOPT 류에 넘긴다.

