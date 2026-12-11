# condensed 블록 삼중대각 해에 잔차 기반 반복 정제 (`block-tridiag-iterative-refinement`)

- 분류: `linear-algebra`
- 병목: `ill-conditioning`, `numerical-drift`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Simple-Robotics/aligator](../../analyses/Simple-Robotics__aligator.md)

- 근거: [include/aligator/gar/parallel-solver.hxx · // iterative refinement (blockTridiagMatMul, blockTridiagRefinementStep)](https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/gar/parallel-solver.hxx)
- 학습에 쓰는 법: 병렬 분해로 생긴 수치 오차를 기존 분해 재사용 정제 몇 번으로 지워 정확도를 지킨다
- 함정: 분해 결과를 보존하려고 diagonal/subdiagonal을 swap하는 버퍼 관리가 필요

```
for (uint i = 0; i < maxRefinementSteps; i++) {
  blockTridiagMatMul<ArMat>(sub, diag, super, kkt_sol_view, err_rhs_view, -1.0);
  condensedErr *= -1;
  if (math::infty_norm(condensedErr) <= condensedThreshold) return true;
  blockTridiagRefinementStep<ArMat>(upFacs, super, ldlt, err_rhs_view);
  condensedKktSolution += condensedErr; }
```

