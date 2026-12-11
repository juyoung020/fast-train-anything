# NaN/Inf 에 도달하면 마지막 유한 상태 반환해 무한 반복 방지 (`nonfinite-guard-early-return`)

- 분류: `convergence-control`
- 병목: `correctness-risk`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PatWie/CppNumericalSolvers](../../analyses/PatWie__CppNumericalSolvers.md)

- 근거: [include/cppoptlib/solver/lbfgs.h · non-finite objective guard](https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/include/cppoptlib/solver/lbfgs.h)
- 학습에 쓰는 법: 학습·최적화 루프에 NaN 감지 시 마지막 정상 체크포인트로 돌아가는 가드를 둔다.

```
// Return the last finite state so the outer stopping criterion fires on the
// zero x-delta and the caller gets a usable result rather than
// grinding through thousands of NaN iterations.
```

