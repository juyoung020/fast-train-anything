# Utility comparing user gradients and Hessians against finite differences (`derivative-check-utility`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Utility that checks user gradients and Hessians against finite differences

## Cases

### [PatWie/CppNumericalSolvers](../../analyses/PatWie__CppNumericalSolvers.md)

- Evidence: [include/cppoptlib/utils/derivatives.h · IsGradientCorrect / IsHessianCorrect](https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/include/cppoptlib/utils/derivatives.h)
- Use in training: Automate finite-difference checks during development for hand-written analytic gradients (reward and dynamics derivatives).

