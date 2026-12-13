# Separate residual and Jacobian evaluation (SplitResidualJacobian) to skip Jacobians on line-search rejection and convergence (`split-residual-jacobian-newton`)

- Category: `gradient-based`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Separate residual and Jacobian evaluation (SplitResidualJacobian) to skip the Jacobian computation on line-search rejection and on convergence

## Cases

### [onurtuncer/Aetherion](../../analyses/onurtuncer__Aetherion.md)

- Evidence: [Aetherion/ODE/RKMK/Core/Newton.h · SplitResidualJacobian](https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/ODE/RKMK/Core/Newton.h), [Aetherion/ODE/RKMK/Core/Newton.h · newton_loop](https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/ODE/RKMK/Core/Newton.h)
- Use in training: In Newton solves for implicit simulation, trim and MPC, skip the expensive Jacobian and linear solve during backtracking line search and the final convergence check.
- Pitfalls: With report_step_norm=true (default), even if the residual criterion is already met it does one more unnecessary Jacobian and QR decomposition to report dx_norm

```
if (!opt.report_step_norm && r_norm <= opt.abs_tol + opt.rel_tol * res.r0_norm) {
    res.converged = true; return res;
}
if (!have_J) newton_jacobian<VecT, MatT>(eval, x, r, J);
```

