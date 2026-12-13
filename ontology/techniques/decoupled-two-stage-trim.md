# Decompose trim into 2x2 CppAD Newton on longitudinal forces/moments (stage 1) and 1D thrust bisection (stage 2) (`decoupled-two-stage-trim`)

- Category: `problem-structure`
- Bottleneck: `ill-conditioning`, `iteration-count`
- Repositories: 1

Also known as: Decompose the trim problem by dimension into a 2x2 CppAD Newton on longitudinal force and moment (stage 1) and a 1D bisection on thrust (stage 2)

## Cases

### [onurtuncer/Aetherion](../../analyses/onurtuncer__Aetherion.md)

- Evidence: [Aetherion/FlightDynamics/Trim/TrimSolver.h · TrimSolver](https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/FlightDynamics/Trim/TrimSolver.h)
- Use in training: In coupled nonlinear equilibrium and initial-condition searches, separate physically weakly coupled variables and improve convergence stability and speed with a small Newton + 1D bisection.
- Pitfalls: For vehicles whose thrust line does not pass through the center of gravity, thrust and pitching moment are coupled, so the sequential decomposition may only be an approximate solution

```
// Stage 1 -- find (alpha, de) from longitudinal force and moment balance (2x2 CppAD tape)
// Stage 2 -- derive required thrust from X-force balance, then bisection in pwr
```

