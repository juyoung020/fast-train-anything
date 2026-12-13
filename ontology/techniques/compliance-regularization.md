# Replace rigid constraints (massless rods) with stiff compliance to avoid DAE singularity (`compliance-regularization`)

- Category: `problem-structure`
- Bottleneck: `correctness-risk`, `ill-conditioning`
- Repositories: 1

## Cases

### [SciML/ModelingToolkitCourse](../../analyses/SciML__ModelingToolkitCourse.md)

- Evidence: [docs/src/lectures/lecture6.md · stiffness_pendulum](https://github.com/SciML/ModelingToolkitCourse/blob/caf41b7ca6ed2c5a3ee2c97be511d690709adc9e/docs/src/lectures/lecture6.md)
- Use in training: When a constrained robot or vehicle model cannot be solved, add physically reasonable flexibility to make it a well-defined ODE.
- Pitfalls: A large stiffness k makes it a stiff ODE requiring an implicit integrator

```
λ ~ k*(L - L_0) # string stiffness
```

