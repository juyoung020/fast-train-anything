# 사용자 기울기·Hessian 을 유한차분과 대조하는 유틸 (`derivative-check-utility`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PatWie/CppNumericalSolvers](../../analyses/PatWie__CppNumericalSolvers.md)

- 근거: [include/cppoptlib/utils/derivatives.h · IsGradientCorrect / IsHessianCorrect](https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/include/cppoptlib/utils/derivatives.h)
- 학습에 쓰는 법: 손으로 쓴 해석적 기울기(보상·동역학 미분)는 개발 중 유한차분 대조를 자동화.

