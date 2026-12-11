# 이산 adjoint 로 형상·운용 변수 기울기, 복소 단계 결과와 대조 (`adjoint-gradient`)

- 분류: `differentiation`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [OpenVSP/OpenVSP](../../analyses/OpenVSP__OpenVSP.md)

- 근거: [src/vsp_aero/Solver/AdjointGradient.C · ADJOINT_GRADIENT](https://github.com/OpenVSP/OpenVSP/blob/db456f703b28991c9fe269a393a297ef12c030aa/src/vsp_aero/Solver/AdjointGradient.C), [src/vsp_aero/TestCases/Rotor/TestResults/compare.complex.gnuplot · prop.gradient vs prop.complex.gradient](https://github.com/OpenVSP/OpenVSP/blob/db456f703b28991c9fe269a393a297ef12c030aa/src/vsp_aero/TestCases/Rotor/TestResults/compare.complex.gnuplot)
- 학습에 쓰는 법: 설계 변수 많은 공력 최적화에서 변수 수와 무관한 비용으로 기울기를 얻는다.
- 함정: adjoint GMRES 도 별도 수렴 계수(AdjointGMRESConvergenceFactor_)

