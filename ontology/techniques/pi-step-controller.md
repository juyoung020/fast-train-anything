# Time-clipping PI step-size controller (safety 0.95, factor 0.2-10, exponents 0.3/0.4) (`pi-step-controller`)

- Category: `convergence-control`
- Bottleneck: `iteration-count`
- Repositories: 2

Also known as: PI/PID step-size control (remembering the previous error, scaling the exponent by order) / Time-clipped PI step-size controller (safety 0.95, factor 0.2-10, exponents 0.3/0.4)

## Cases

### [SciML/OrdinaryDiffEq.jl](../../analyses/SciML__OrdinaryDiffEq.jl.md)

- Evidence: [lib/OrdinaryDiffEqCore/src/integrators/controllers.jl · PIController, PIDController, stepsize_controller!](https://github.com/SciML/OrdinaryDiffEq.jl/blob/fff26e8ae9f8e659f7bd40fe3898d585eac84afb/lib/OrdinaryDiffEqCore/src/integrators/controllers.jl)
- Use in training: In adaptive-integration sims, reduce rejected steps to reduce rollout tail latency
- Pitfalls: beta1/beta2 defaults differ per solver (DEFAULTBETA1S), so change them together when swapping solvers

### [pnkraemer/probdiffeq](../../analyses/pnkraemer__probdiffeq.md)

- Evidence: [probdiffeq/_ivpsolve/controllers.py · ProportionalIntegral](https://github.com/pnkraemer/probdiffeq/blob/95113e29514a430c53dbb4c7dd66633b1fcaef66/probdiffeq/_ivpsolve/controllers.py)
- Use in training: Adopt a PI controller, which has fewer rejections than an I controller, when using adaptive sims

```
gain_integral = error_power**self.exponent_integral
gain_proportional = (error_power / error_norm_inv_prev) ** self.exponent_proportional
```

