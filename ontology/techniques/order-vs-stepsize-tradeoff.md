# Treat work as f-evaluation count; choose the order maximizing h at the tolerance (practically 3rd to 9th order) (`order-vs-stepsize-tradeoff`)

- Category: `algo-selection`
- Bottleneck: `iteration-count`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Count work as f evaluations and choose the order that maximizes h at the tolerance (practical orders 3-9)

## Cases

### [SciML/ModelingToolkitCourse](../../analyses/SciML__ModelingToolkitCourse.md)

- Evidence: [docs/src/lectures/lecture3.md · The Fundamental Tension in ODE Solvers / Optimal Order](https://github.com/SciML/ModelingToolkitCourse/blob/caf41b7ca6ed2c5a3ee2c97be511d690709adc9e/docs/src/lectures/lecture3.md)
- Use in training: When choosing a sim integrator, compare by the number of f evaluations needed to reach the target error rather than cost per step.
- Pitfalls: If the Jacobian eigenvalues are large (stiff), h is bound by stability so low order is favorable

```
the purpose of a good ODE solver is to choose an h as large as possible in order to
achieve a given error tolerance ... In practice, this has empirically been found to be
between 3-9
```

