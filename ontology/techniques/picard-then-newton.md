# A few Picard iterations then switch to Newton + relaxation factor schedule (`picard-then-newton`)

- Category: `warm-start-continuation`
- Bottleneck: `ill-conditioning`, `iteration-count`
- Repositories: 1

Also known as: Switch to Newton after a few Picard iterations + a relaxation-factor schedule

## Cases

### [precise-simulation/featool-multiphysics](../../analyses/precise-simulation__featool-multiphysics.md)

- Evidence: [solvestat.m · nsolve <0 - |nsolve|-Picard steps before Newton; nlrlx 0.5*(1+(it>5))](https://github.com/precise-simulation/featool-multiphysics/blob/1fca801ad3c54cf7e2c90b0bf3c2e21255e4bcef/solvestat.m)
- Use in training: In inner nonlinear solves (implicit integration, contact), enter the convergence region with robust fixed-point iteration and then converge quickly with Newton
- Pitfalls: The Jacobian default (jac=0) is numerical differentiation - expensive - assemble directly if a symbolic Jacobian structure is provided

