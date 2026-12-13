# Reuse the EqSolution workspace and last converged seed (temperature, moles, active condensed phases) across sweeps, auto-rollback to a safe seed on nonconvergence (`warm-start-seed-rollback`)

- Category: `warm-start-continuation`
- Bottleneck: `iteration-count`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Reuse the EqSolution workspace and the last converged seed (temperature, moles, active condensed phases) across sweeps, automatically rolling back to a safe seed on non-convergence

## Cases

### [nasa/cea](../../analyses/nasa__cea.md)

- Evidence: [source/equilibrium.f90 · EqSolver_solve](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/equilibrium.f90), [source/equilibrium.f90 · EqSolution_save_seed](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/equilibrium.f90), [source/rocket.f90 · RocketSolution](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/rocket.f90)
- Use in training: In nozzle expansion stations, combustion pressure/equivalence-ratio table generation and consecutive simulation steps, reuse the previous equilibrium solution as the initial value to cut Newton iterations and allocations.
- Pitfalls: Not resetting the temporary Newton step state of the previous solve (pi_prev, j_switch, tsize) causes convergence failure on reuse, so reset_iteration_state is essential

```
was_converged = soln%converged
if (.not. was_converged) then
    call EqSolution_restore_seed(soln)
end if
call EqSolution_reset_iteration_state(soln)
```

