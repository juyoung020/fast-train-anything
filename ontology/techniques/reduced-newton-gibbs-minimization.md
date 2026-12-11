# Gibbs 최소화를 원소 라그랑주 승수로 축약한 Newton(로그 변수·이완·대칭 linsolve)으로 풀이 (`reduced-newton-gibbs-minimization`)

- 분류: `gradient-based`
- 병목: `ill-conditioning`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [CombustionToolbox/combustion_toolbox](../../analyses/CombustionToolbox__combustion_toolbox.md)

- 근거: [+combustiontoolbox/+equilibrium/@EquilibriumSolver/equilibriumGibbs.m · equilibriumGibbs/equilibriumLoop](https://github.com/CombustionToolbox/combustion_toolbox/blob/fe1c1c68db50fbd5788c0d860366ce9357889685/+combustiontoolbox/+equilibrium/@EquilibriumSolver/equilibriumGibbs.m)
- 학습에 쓰는 법: 희소 제약 최적화(질량 보존·원소 균형)를 축약 계로 풀어 행렬 크기를 원소 수로 줄인다
- 함정: NaN/Inf 해가 나오면 이온 제거·초기 종 집합 복원 후 재시도(최대 3회)
- 함정: 응축상은 슬랙 변수(tau)와 별도 루프로 판정

```
J = update_matrix_J(A0_T, J22, N, NP, indexGas, indexCondensed, NS - NG, psi_j);
[x, ~] = linsolve(J, b, opts);   % opts.SYM = true
deltaGas = obj.relaxFactorGas(NP, N(indexGas), Delta_ln_nj, Delta_ln_NP);
N(indexGas) = N(indexGas) .* exp(deltaGas * Delta_ln_nj);
```

