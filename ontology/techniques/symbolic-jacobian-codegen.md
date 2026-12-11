# 상태·입력 Jacobian 을 기호 미분 후 코드 생성 (`symbolic-jacobian-codegen`)

- 분류: `differentiation`
- 병목: `correctness-risk`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [simupy/simupy](../../analyses/simupy__simupy.md)

- 근거: [simupy/systems/symbolic.py · update_state_jacobian_function / update_input_jacobian_function](https://github.com/simupy/simupy/blob/1c2c43af5d2363b8e85628a0681d2598ee00dd00/simupy/systems/symbolic.py)
- 학습에 쓰는 법: 선형화(LQR·평형점)·암시적 적분에 필요한 Jacobian 을 수치 차분 대신 생성 코드로

