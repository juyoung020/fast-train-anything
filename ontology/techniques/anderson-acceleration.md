# 고정점 반복(ADMM)에 Anderson 가속 + 악화 시 이력 리셋 안전장치 (`anderson-acceleration`)

- 분류: `convergence-control`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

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

