# PSO inertia-weight decay schedule (quick/exhaustive profiles) (`inertia-schedule-profiles`)

- Category: `gradient-free`
- Bottleneck: `iteration-count`
- Repositories: 1

## Cases

### [jxjo/Xoptfoil2](../../analyses/jxjo__Xoptfoil2.md)

- Evidence: [src/fortran/particle_swarm.f90 · convergence_profile (whigh, wlow, convrate)](https://github.com/jxjo/Xoptfoil2/blob/5a10807f06662d1519bbfa1f995cc3f7f03a0016/src/fortran/particle_swarm.f90)
- Use in training: Evolutionary-search HPO exposes the explore-to-converge transition speed as profiles to fit the budget.

