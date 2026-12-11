# 다중 사격 갭을 남긴 채 시작해 선탐색으로 갭과 비용을 함께 줄이는 FDDP(+ 스레드 수 기반 하이브리드 사격 구간) (`feasibility-driven-multiple-shooting`)

- 분류: `warm-start-continuation`
- 병목: `ill-conditioning`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [loco-3d/crocoddyl](../../analyses/loco-3d__crocoddyl.md)

- 근거: [include/crocoddyl/core/solvers/fddp.hxx · SolverFDDPTpl ctor (HybridShoot Tshoot = T / max(3, nthreads)), tryStep, dPhiexp_](https://github.com/loco-3d/crocoddyl/blob/4d12efc344344d2bcfc8a9ffdd67df4b1afea70d/include/crocoddyl/core/solvers/fddp.hxx)
- 학습에 쓰는 법: 궤적 최적화로 RL 시연·초기화 데이터를 만들 때 비실현 초기 추측(보간 궤적)을 그대로 넣어도 수렴.
- 함정: 단일 사격(SingleShoot)이면 동역학 실현성 항을 무시.

```
const std::size_t Tshoot = std::max(std::size_t(1),
    problem_->get_T() / std::max((std::size_t)3, problem_->get_nthreads()));
dPhiexp_ = dVexp_ + steplength_ * upsilon_ * dfeas_;
```

