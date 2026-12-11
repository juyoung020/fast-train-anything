# rho=1/s·y 를 쌍 삽입 시 한 번 계산해 순환 버퍼에 저장 (`cache-rho-at-insertion`)

- 분류: `memory-layout`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PatWie/CppNumericalSolvers](../../analyses/PatWie__CppNumericalSolvers.md)

- 근거: [include/cppoptlib/solver/lbfgs.h · rho_memory_ / two-loop recursion](https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/include/cppoptlib/solver/lbfgs.h)
- 학습에 쓰는 법: 반복마다 다시 계산하는 불변량은 생성 시점에 저장한다.

```
// `rho = 1 / s^T y` was computed once at pair insertion ... The
// previous per-iteration recomputation ... cost two extra dot products per pair per iteration.
```

