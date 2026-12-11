# 수렴한 Jacobian을 재사용해 dN/dT, dN/dp 해석 감도를 추가 비용 없이 계산 (`solution-sensitivity-reuse`)

- 분류: `differentiation`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [CombustionToolbox/combustion_toolbox](../../analyses/CombustionToolbox__combustion_toolbox.md)

- 근거: [+combustiontoolbox/+equilibrium/@EquilibriumSolver/equilibriumDerivatives.m · equilibriumDerivatives](https://github.com/CombustionToolbox/combustion_toolbox/blob/fe1c1c68db50fbd5788c0d860366ce9357889685/+combustiontoolbox/+equilibrium/@EquilibriumSolver/equilibriumDerivatives.m)
- 학습에 쓰는 법: 내부 풀이의 수렴 Jacobian으로 암묵 미분(implicit function theorem) 감도를 얻는다

