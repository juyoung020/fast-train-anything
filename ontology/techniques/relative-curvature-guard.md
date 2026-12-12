# L-BFGS 쌍 채택을 s·y > eps·/s/·/y/ 상대 기준으로(절대·과격한 cautious 기준 폐기) (`relative-curvature-guard`)

- 분류: `gradient-based`
- 병목: `iteration-count`, `numerical-drift`
- 사용 저장소: 1개

다른 이름: L-BFGS 쌍 채택을 s·y > eps·|s|·|y| 상대 기준으로(절대·과격한 cautious 기준 폐기)

## 사례

### [PatWie/CppNumericalSolvers](../../analyses/PatWie__CppNumericalSolvers.md)

- 근거: [include/cppoptlib/solver/lbfgs.h · Lbfgs::OptimizationStep (Curvature Condition Check)](https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/include/cppoptlib/solver/lbfgs.h)
- 효과: claim: MGH 10 Meyer 에서 유효 쌍 76% 거부 문제 해소; source: include/cppoptlib/solver/lbfgs.h; conditions: 주석
- 학습에 쓰는 법: L-BFGS 로 정책·시스템식별 파라미터를 맞출 때 곡률 검사는 스케일 불변 상대 기준으로.
- 함정: 절대 기준 |s^T y|<eps 는 수렴 근처 작은 스케일에서 유효 쌍을 조용히 버림

```
// accept the pair iff `s^T y > eps_machine * ||s|| * ||y||`. ...
// The earlier cautious update `s^T y > ||s||^2 * ||g|| * 1e-6` was too aggressive on badly-scaled
// problems with large `||g||` (e.g. MGH 10 Meyer rejected 76% of
// otherwise-valid pairs, crippling the history buffer).
```

