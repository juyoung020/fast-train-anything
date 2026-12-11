# 라인서치 마지막 평가의 (값, 기울기)를 다음 반복 상태로 그대로 사용 (`reuse-linesearch-evaluation`)

- 분류: `training-loop`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PatWie/CppNumericalSolvers](../../analyses/PatWie__CppNumericalSolvers.md)

- 근거: [include/cppoptlib/solver/lbfgs.h · linesearch Search (State-returning overload)](https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/include/cppoptlib/solver/lbfgs.h)
- 학습에 쓰는 법: 목적 평가가 비싸면(시뮬 롤아웃) 이미 계산된 값·기울기를 상태에 캐시해 재평가를 없앤다.

```
// `next` whose `(value, gradient)` are
// captured from the line search's last internal evaluation.  No
// redundant evaluations in either direction.
```

