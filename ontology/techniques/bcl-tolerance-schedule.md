# 증강 라그랑지안 외부 루프의 BCL식 허용오차·벌점 스케줄 (`bcl-tolerance-schedule`)

- 분류: `convergence-control`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Simple-Robotics/aligator](../../analyses/Simple-Robotics__aligator.md)

- 근거: [include/aligator/solvers/proxddp/solver-proxddp.hxx · SolverProxDDPTpl::run (updateTolsOnSuccess, updateTolsOnFailure, setAlmPenalty)](https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/solvers/proxddp/solver-proxddp.hxx)
- 학습에 쓰는 법: 제약 정책 최적화(라그랑지안 RL)에서도 내부 문제를 처음엔 느슨하게, 실현가능성이 좋아질 때만 조여 총 반복을 줄인다
- 함정: 벌점이 하한에 닿으면 초기값으로 리셋하는 분기 필요

```
if (results_.prim_infeas <= prim_tol_) { do { updateTolsOnSuccess(); }
  while (workspace_.inner_criterion < inner_tol_); ... }
else { setAlmPenalty(mu_penal_ * bcl_params.mu_update_factor); updateTolsOnFailure();
  if (math::scalar_close(mu_penal_, bcl_params.mu_lower_bound)) setAlmPenalty(mu_init_); }
```

