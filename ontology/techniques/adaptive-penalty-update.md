# 벌점·로그/역 장벽(relaxed barrier) 손실로 제약을 미분 가능한 항으로 (`adaptive-penalty-update`)

- 분류: `gradient-based`
- 병목: `correctness-risk`, `ill-conditioning`, `iteration-count`
- 사용 저장소: 2개

다른 이름: ADMM 벌점 rho를 스펙트럼(최대·최소 고유값)/OSQP/선형 규칙으로 적응 갱신 / 벌점·로그/역 장벽(relaxed barrier) 손실로 제약을 미분 가능한 항으로

## 사례

### [pnnl/neuromancer](../../analyses/pnnl__neuromancer.md)

- 근거: [src/neuromancer/loss.py · PenaltyLoss / BarrierLoss](https://github.com/pnnl/neuromancer/blob/3f71d76088711e181624d01d3063af38c5565260/src/neuromancer/loss.py)
- 학습에 쓰는 법: 학습형 최적화·안전 RL 에서 제약 위반을 손실로 넣는다.
- 함정: 장벽은 실행 불가 영역에서 정의되지 않음 - upper_bound·shift 로 완화

```
self.barriers = {'log10': lambda value: -torch.log10(-value), ...}
```

### [stack-of-tasks/pinocchio](../../analyses/stack-of-tasks__pinocchio.md)

- 근거: [include/pinocchio/src/algorithm/solvers/admm-solver.hxx · ADMMSpectralUpdateRule / ADMMOSQPUpdateRule / ADMMLinearUpdateRule](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/algorithm/solvers/admm-solver.hxx)
- 학습에 쓰는 법: 스텝 안 반복 풀이의 벌점·스텝 크기를 문제 조건수에 맞춰 자동 조정하면 고정 설정보다 적은 반복으로 수렴한다
- 함정: rho를 바꾸면 분해(updateDamping)를 다시 해야 하므로 rho_min_update_frequency로 갱신 빈도 제한

```
admm_update_rule_container.spectral_rule = ADMMSpectralUpdateRule(
  settings.ratio_primal_dual, ..., settings.spectral_rho_power_factor);
ws.delassus_largest_eigenvalue = computeDelassusLargestEigenvalue(G, ws);  // Lanczos
```

