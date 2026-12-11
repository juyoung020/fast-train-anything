# CombustionToolbox/combustion_toolbox 분석 (relevance: partial)
MATLAB 연소·충격파·로켓 도구. 커밋 `fe1c1c6`. 속도 수치 미확인.

## 기법
1. **축약 Newton Gibbs 최소화** `+equilibrium/@EquilibriumSolver/equilibriumGibbs.m` — 원소 라그랑주 승수로 축약, 로그 몰수 갱신, 이완 계수, `linsolve(opts.SYM)`, NaN이면 종 집합 복원 재시도.
2. **미량종 활성 집합 제거** `updateTemp`, `removeElements`.
3. **직전 해 warm start** `molesGuess` 하한 처리.
4. **수렴 Jacobian 재사용 감도** `equilibriumDerivatives.m`.

## 학습에 쓰는 법
제약 내부 풀이 축소(활성 집합), 직전 해 초기값, 암묵 미분으로 감도.

## 출처
- https://github.com/CombustionToolbox/combustion_toolbox/blob/fe1c1c68db50fbd5788c0d860366ce9357889685/%2Bcombustiontoolbox/%2Bequilibrium/%40EquilibriumSolver/equilibriumGibbs.m
