# Compute solution derivatives of root-finding via implicit function theorem (ImplicitAD.implicit) instead of tracing iterations with AD (`implicit-function-ad`)

- Category: `differentiation`
- Bottleneck: `memory-capacity`, `wallclock-eval-cost`
- Repositories: 2

Also known as: Compute solution derivatives via the implicit function theorem (ImplicitAD.implicit) instead of tracing root-finding iterations with AD / Wrap the inner solve as a differentiable operator (Callback) providing the Jacobian and Hessian at the solution point

## Cases

### [byuflowlab/CCBlade.jl](../../analyses/byuflowlab__CCBlade.jl.md)

- Evidence: [src/CCBlade.jl · phistar = implicit(solve, residual, xv, pv)](https://github.com/byuflowlab/CCBlade.jl/blob/2a3838d10703d805d5b864de95165a57a09b6bbb/src/CCBlade.jl)
- Use in training: When a differentiable sim contains iterative solves (root finding, implicit integration), get gradients at the converged solution via the implicit function theorem instead of backpropagating through unrolled iterations, saving memory and time
- Pitfalls: Derivatives degrade when the residual's partial w.r.t. phi is near 0 (estimate)

```
if implicitad_option
    phistar = implicit(solve, residual, xv, pv)
else
    phistar = solve(xv, pv)
```

### [nasa/condor](../../analyses/nasa__condor.md)

- Evidence: [src/condor/solvers/casadi_warmstart_wrapper.py · construct_jacobian_and_callback / eval_jacobian / eval_hessian](https://github.com/nasa/condor/blob/272b8d5c86e49f8fa5682433fca2d3ea6a3b3808/src/condor/solvers/casadi_warmstart_wrapper.py)
- Use in training: In nested optimization, cut the outer gradient cost by computing sensitivities at the last solution instead of re-solving the inner problem.
- Pitfalls: Uses the stored solution only when equal to last_p, otherwise computes the Jacobian from the estimated initial guess - may be the sensitivity at a non-solution point (code comment 'try to update guess?')

```
def eval_jacobian(self, run_p):
    if np.all(self.last_p == run_p):
        jac_x, jac_p = self.placeholder_jacobian(self.last_x, run_p, [])
```

