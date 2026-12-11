# 내장 오차추정 ESDIRK/RK(DP54·BS32·ESDIRK43 등) 적응 스텝 + 거부 시 되돌리기 (`adaptive-esdirk-error-control`)

- 분류: `integrator-solver`
- 병목: `iteration-count`, `numerical-drift`
- 사용 저장소: 1개

## 사례

### [pathsim/pathsim](../../analyses/pathsim__pathsim.md)

- 근거: [src/pathsim/solvers/_rungekutta.py · ExplicitRungeKutta](https://github.com/pathsim/pathsim/blob/5a76293c7ab3fac14528721a823ecdfb659b6177/src/pathsim/solvers/_rungekutta.py), [src/pathsim/solvers/esdirk43.py · ESDIRK43](https://github.com/pathsim/pathsim/blob/5a76293c7ab3fac14528721a823ecdfb659b6177/src/pathsim/solvers/esdirk43.py)
- 학습에 쓰는 법: 강성 서브시스템이 있는 오프라인 데이터 생성은 ESDIRK 적응 스텝으로, 학습 루프 환경은 고정 스텝으로 나눠 쓴다.
- 함정: 적응 스텝은 배치·GPU 병렬과 상충(개체마다 dt 다름) - 학습 환경엔 고정 스텝이 보통 유리

