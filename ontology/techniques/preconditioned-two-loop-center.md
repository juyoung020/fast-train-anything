# Hessian 대각 전처리는 two-loop 의 중심(H0)에만 적용, 없으면 gamma 스케일 (`preconditioned-two-loop-center`)

- 분류: `gradient-based`
- 병목: `ill-conditioning`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PatWie/CppNumericalSolvers](../../analyses/PatWie__CppNumericalSolvers.md)

- 근거: [include/cppoptlib/solver/lbfgs.h · Preconditioner for the two-loop recursion](https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/include/cppoptlib/solver/lbfgs.h)
- 학습에 쓰는 법: 준뉴턴 업데이트에 대각 스케일을 쓸 때 초기 근사에만 넣는다.
- 함정: 시작 벡터까지 전처리하면 저장된 s,y 와 공간이 섞여 재귀가 망가짐

```
// Crucially, do NOT precondition the starting vector of the recursion:
// the stored `(s_k, y_k)` pairs live in the unpreconditioned space
// ... the usual Cholesky-style scalar `scaling_factor_` is used as `H_0` instead.
```

