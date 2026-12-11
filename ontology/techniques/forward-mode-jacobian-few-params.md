# 파라미터 수가 적고 출력이 많은 잔차는 jacfwd(순방향)로 정확한 Jacobian (`forward-mode-jacobian-few-params`)

- 분류: `differentiation`
- 병목: `numerical-drift`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [alphabench/aeroid](../../analyses/alphabench__aeroid.md)

- 근거: [src/aeroid/autodiff.py · jax.jit(jax.jacfwd(outputs_fn))](https://github.com/alphabench/aeroid/blob/3c876ee2068a672536b16abb009cce8c2c55052f/src/aeroid/autodiff.py), [src/aeroid/estimation.py · identify(gradient='jax')](https://github.com/alphabench/aeroid/blob/3c876ee2068a672536b16abb009cce8c2c55052f/src/aeroid/estimation.py)
- 학습에 쓰는 법: 시뮬 파라미터 몇 개를 데이터에 맞출 때 유한차분 대신 순방향 AD Jacobian 으로 함수 평가 수와 잡음을 줄인다.
- 함정: 적응 적분기(solve_ivp) 결과와는 1e-4 상대 수준 차이(README). 거친 샘플링이면 substeps 를 올림

