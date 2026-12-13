# OpenMP schedule(dynamic) + per-thread temp lists since interaction list lengths vary per loop (`openmp-dynamic-schedule`)

- Category: `cpu-parallel`
- Bottleneck: `load-imbalance`
- Repositories: 2

Also known as: Evaluate individuals with uneven evaluation times using OpenMP SCHEDULE(DYNAMIC) / Interaction-list length differs per loop, so OpenMP schedule(dynamic) + per-thread temporary lists

## Cases

### [OpenVSP/OpenVSP](../../analyses/OpenVSP__OpenVSP.md)

- Evidence: [src/vsp_aero/Solver/VSP_Solver.C · #pragma omp parallel for ... schedule(dynamic); TempInteractionList_[cpu]](https://github.com/OpenVSP/OpenVSP/blob/db456f703b28991c9fe269a393a297ef12c030aa/src/vsp_aero/Solver/VSP_Solver.C)
- Use in training: CPU parallel loops with per-entity workload differences use dynamic scheduling to reduce load imbalance.
- Pitfalls: Reverse (adjoint) accumulation uses reduction(+:array) - per-thread copies of the array size in memory

```
#pragma omp parallel for private(Level,Loop,U,V,W,j,VortexEdge,xyz,q) schedule(dynamic)
```

### [jxjo/Xoptfoil2](../../analyses/jxjo__Xoptfoil2.md)

- Evidence: [src/fortran/particle_swarm.f90 · particle_swarm (!$omp do SCHEDULE(DYNAMIC))](https://github.com/jxjo/Xoptfoil2/blob/5a10807f06662d1519bbfa1f995cc3f7f03a0016/src/fortran/particle_swarm.f90), [docs/run_xoptfoil2/cpu_threads.md · cpu_threads = -1](https://github.com/jxjo/Xoptfoil2/blob/5a10807f06662d1519bbfa1f995cc3f7f03a0016/docs/run_xoptfoil2/cpu_threads.md)
- Use in training: Hand CPU env rollouts with varying episode lengths to workers via a dynamic work queue instead of static partitioning.
- Pitfalls: Default cpu_threads=-1 leaves one thread free

```
! Use OMP DYNAMIC (and not STATIC which is default) so every thread will take a new "i"
! when it finished its task. In summary this is much faster as calculation time differs
! very much depending if a xfoil calculation will be made or not (geo constraints!)
!$omp do SCHEDULE(DYNAMIC)
```

