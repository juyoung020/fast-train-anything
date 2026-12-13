# Augmented Lagrangian/penalty outer loop: penalty ×5, inner tolerance tightened gradually ε←max(ε, βε) (`alm-penalty-tolerance-schedule`)

- Category: `convergence-control`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: Augmented Lagrangian / penalty outer loop - penalty x5 increase, inner tolerance eps <- max(eps, beta*eps) gradually tightened

## Cases

### [alphaville/optimization-engine](../../analyses/alphaville__optimization-engine.md)

- Evidence: [rust/src/alm/alm_optimizer.rs · AlmOptimizer (penalty_update_factor 5.0, epsilon_tolerance 1e-6, with_inner_tolerance_update_factor)](https://github.com/alphaville/optimization-engine/blob/e243d0992ba0b091287199ed8b4d3bc9a63fcf35/rust/src/alm/alm_optimizer.rs)
- Use in training: In constrained RL (Lagrange multipliers), schedule multiplier updates together with inner accuracy.
- Pitfalls: Raise the penalty only when constraint violation does not drop by ratio theta (avoids needless ill-conditioning).

