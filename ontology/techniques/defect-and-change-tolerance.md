# Terminate on both residual and solution-change criteria (`defect-and-change-tolerance`)

- Category: `convergence-control`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: Terminate only when both residual and solution-change criteria are met

## Cases

### [precise-simulation/featool-multiphysics](../../analyses/precise-simulation__featool-multiphysics.md)

- Evidence: [solvestat.m · toldef 1e-6, tolchg 1e-6, reldef, relchg](https://github.com/precise-simulation/featool-multiphysics/blob/1fca801ad3c54cf7e2c90b0bf3c2e21255e4bcef/solvestat.m)
- Use in training: Judge the end of an iterative solve by both the residual and the update size to prevent over-iteration and early stopping

