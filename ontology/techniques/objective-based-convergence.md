# 힘 잔차·변위 증분·반복 상한 3중 수렴 판정 (`objective-based-convergence`)

- 분류: `convergence-control`
- 병목: `iteration-count`, `wallclock-eval-cost`
- 사용 저장소: 6개

다른 이름: Newton 종료를 abstol·reltol(첫 갱신 대비) + 반올림 정체(tol_round, max_round) 로 / 기울기 노름 + 최근 past 반복 상대 정체(plateau) 이중 종료, 보수 프리셋 별도 / 잔차 대신 힘 계수 안정으로 수렴 판정(forces_tol 1e-4) / 정규화 기울기 Adam 은 목적값 정체(patience)로 종료 / 후행 60회 창의 Cd 표준편차 < max(0.002, 0.005·|평균 Cd|) 이면 controlDict stopAt→writeNow로 정지 / 힘 잔차·변위 증분·반복 상한 3중 수렴 판정

## 사례

### [ONSAS/ONSAS](../../analyses/ONSAS__ONSAS.md)

- 근거: [src/core/convergenceTest.m · convergenceTest](https://github.com/ONSAS/ONSAS/blob/20ff7941dba283810d8b9dd035e18c07a2a81d23/src/core/convergenceTest.m)
- 학습에 쓰는 법: 내부 뉴턴 루프 종료를 상대 힘·상대 변위로 판정하고 상한 도달은 별도로 집계한다.
- 함정: 최대 반복 도달도 booleanConverged=1 로 진행(경고만) - 조용한 비수렴 위험

```
logicDispStop = (normadeltau < (normaUk * stopTolDeltau));
logicForcStop = (deltaErrLoad < ((normFext + (normFext < stopTolForces)) * stopTolForces)) * (deltaErrLoad > 0);
```

### [OwenTWebb/slipstream](../../analyses/OwenTWebb__slipstream.md)

- 근거: [backend/app/runner.py · Runner._converged / _settled / _request_stop](https://github.com/OwenTWebb/slipstream/blob/11a127cfa138ca7a73b39753df79719809ca4c9b/backend/app/runner.py)
- 효과: claim: 풀이 시간 30–40% 절감; source: README.md; conditions: 조건 미기재
- 학습에 쓰는 법: 학습·평가 루프를 목적 지표(평가 수익·손실)의 후행 창 분산이 절대/상대 허용오차 아래로 떨어지면 끊는 자동 조기 종료로 쓴다
- 함정: 반복 예산의 40% 전에는 판정하지 않는다(초기 과도 구간 오판 방지)
- 함정: 잔차가 아니라 목적량(Cd)으로 판정해야 실제로 필요한 출력이 수렴한 시점에 멈춘다

```
AUTOSTOP_WINDOW = 60; AUTOSTOP_ABS_TOL = 0.002; AUTOSTOP_REL_TOL = 0.005; AUTOSTOP_MIN_FRAC = 0.4
if it < cls.AUTOSTOP_MIN_FRAC * iterations or len(cd) < cls.AUTOSTOP_WINDOW: return False
return std < max(cls.AUTOSTOP_ABS_TOL, cls.AUTOSTOP_REL_TOL * mean)
new = re.sub(r"^(\s*stopAt\s+)\w+\s*;", r"\1writeNow;", text, count=1, flags=re.MULTILINE)
```

### [PatWie/CppNumericalSolvers](../../analyses/PatWie__CppNumericalSolvers.md)

- 근거: [include/cppoptlib/solver/progress.h · DefaultStoppingSolverProgress / ConservativeStoppingSolverProgress](https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/include/cppoptlib/solver/progress.h), [README.md · Stopping criteria](https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/README.md)
- 효과: claim: 보수 프리셋은 잘 풀리는 문제에서 평가 수 몇 배; source: README.md; conditions: past=5, delta=1e-10
- 학습에 쓰는 법: 조기종료 기준을 기본/보수 프리셋으로 두고 평탄 구간 있는 문제는 보수형.
- 함정: 평탄 구간이 있는 문제에서 기본 plateau 기준이 중간 평지를 최소로 착각

```
Gradient norm. |g|_inf < 1e-5 * max(1, |x|_inf)
Plateau. The objective has moved by less than 1e-6 (relative to max(1, |f|)) over the last 3 iterations.
```

### [WIAS-PDELib/VoronoiFVM.jl](../../analyses/WIAS-PDELib__VoronoiFVM.jl.md)

- 근거: [src/vfvm_solvercontrol.jl · abstol / reltol / tol_round / max_round](https://github.com/WIAS-PDELib/VoronoiFVM.jl/blob/0e89c506fe5e16a9313599b26735a85ffc9e140e/src/vfvm_solvercontrol.jl)
- 학습에 쓰는 법: 부동소수 한계에서 더 줄지 않는 잔차를 무한 반복하지 않게 정체 검출 종료.

### [giovannicatalani/jax-rans](../../analyses/giovannicatalani__jax-rans.md)

- 근거: [src/jaxrans/core/config.py · ConvergenceConfig.forces_tol (default 1.0e-4)](https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/src/jaxrans/core/config.py)
- 효과: claim: RAE 2822 6000 → 940 반복, 841 s → 57 s, 힘 동일; source: CHANGELOG.md; conditions: A100
- 학습에 쓰는 법: 보상·평가에 쓰이는 출력량이 안정되면 내부 솔버 반복을 끊는다.

### [the-dual-space/pysampling](../../analyses/the-dual-space__pysampling.md)

- 근거: [src/pysampling/algorithms/riesz.py · RieszEnergySampling._sample](https://github.com/the-dual-space/pysampling/blob/e509d965bc01fdca76443475c8c714e09ee55817/src/pysampling/algorithms/riesz.py)
- 학습에 쓰는 법: 학습 조기종료도 정규화된 갱신량이 아닌 목적(검증 지표) 정체로 판정하고 최고 상태를 보관한다.
- 함정: 정규화 기울기에서 스텝 크기 기준 종료는 영원히 안 걸림

```
# (Normalized gradients keep the step size ~constant, so a step-size
# threshold would never trigger -- track the objective instead.)
if energy < best_energy - 1e-12: best, best_energy, stalled = X.copy(), energy, 0
else: stalled += 1; if stalled >= self.patience: break
```

