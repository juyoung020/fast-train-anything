# 대수 루프 닫는 연결(ConnectionBooster)에만 Anderson 가속 고정점 반복 (`anderson-acceleration`)

- 분류: `convergence-control`
- 병목: `iteration-count`
- 사용 저장소: 2개

다른 이름: 고정점 반복(ADMM)에 Anderson 가속 + 악화 시 이력 리셋 안전장치 / 대수 루프 닫는 연결(ConnectionBooster)에만 Anderson 가속 고정점 반복

## 사례

### [pathsim/pathsim](../../analyses/pathsim__pathsim.md)

- 근거: [src/pathsim/optim/booster.py · ConnectionBooster](https://github.com/pathsim/pathsim/blob/5a76293c7ab3fac14528721a823ecdfb659b6177/src/pathsim/optim/booster.py), [src/pathsim/optim/anderson.py · Anderson.step](https://github.com/pathsim/pathsim/blob/5a76293c7ab3fac14528721a823ecdfb659b6177/src/pathsim/optim/anderson.py)
- 학습에 쓰는 법: 암시적 적분·대수 루프·내부 고정점 반복(예 트림)에 Anderson 가속을 붙여 반복 수를 줄인다.
- 함정: 히스토리 m 도달 시 restart 옵션, 특이 시 _singular_step 처리
- 함정: NewtonAnderson 변형으로 야코비안 정보 결합 가능

```
self.accelerator = Anderson(tolerance_abs=tolerance_fpi, tolerance_rel=tolerance_fpi_rel)
...
C, *_ = np.linalg.lstsq(dR.T, _res, rcond=None)
```

### [stack-of-tasks/pinocchio](../../analyses/stack-of-tasks__pinocchio.md)

- 근거: [include/pinocchio/src/algorithm/solvers/admm-solver.hxx · ADMMConstraintSolverTpl::solve (anderson_history)](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/algorithm/solvers/admm-solver.hxx), [include/pinocchio/src/algorithm/solvers/anderson-acceleration.hxx · AndersonAcceleration](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/algorithm/solvers/anderson-acceleration.hxx)
- 학습에 쓰는 법: 접촉 풀이·암시적 적분처럼 반복 고정점 문제가 스텝 안에 있으면 Anderson 가속으로 반복 수를 줄여 스텝 시간을 줄인다
- 함정: 가속 반복이 원시 실현가능성을 악화시키면 가속 전 반복으로 되돌리고 이력을 비워야 한다

```
ws.anderson_history.fit();
ws.anderson_history.getAcceleratedIterates(ws.x_anderson, ws.z_anderson);
if (anderson_primal_feasibility >= anderson_previous_primal_feasibility
    && ws.anderson_history.size() == ws.anderson_history.capacity())
  { ... ws.anderson_history.clear(); }
```

