# ADMM 벌점 rho를 스펙트럼(최대·최소 고유값)/OSQP/선형 규칙으로 적응 갱신 (`adaptive-penalty-update`)

- 분류: `convergence-control`
- 병목: `ill-conditioning`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [stack-of-tasks/pinocchio](../../analyses/stack-of-tasks__pinocchio.md)

- 근거: [include/pinocchio/src/algorithm/solvers/admm-solver.hxx · ADMMSpectralUpdateRule / ADMMOSQPUpdateRule / ADMMLinearUpdateRule](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/algorithm/solvers/admm-solver.hxx)
- 학습에 쓰는 법: 스텝 안 반복 풀이의 벌점·스텝 크기를 문제 조건수에 맞춰 자동 조정하면 고정 설정보다 적은 반복으로 수렴한다
- 함정: rho를 바꾸면 분해(updateDamping)를 다시 해야 하므로 rho_min_update_frequency로 갱신 빈도 제한

```
admm_update_rule_container.spectral_rule = ADMMSpectralUpdateRule(
  settings.ratio_primal_dual, ..., settings.spectral_rho_power_factor);
ws.delassus_largest_eigenvalue = computeDelassusLargestEigenvalue(G, ws);  // Lanczos
```

