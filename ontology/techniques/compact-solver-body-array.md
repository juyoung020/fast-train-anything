# Only awake dynamic/kinematic bodies in a contiguous SolverBody array (static and sleeping use a dummy) (`compact-solver-body-array`)

- Category: `memory-layout`
- Bottleneck: `cache-miss`, `memory-bandwidth`
- Repositories: 1

## Cases

### [avianphysics/avian](../../analyses/avianphysics__avian.md)

- Evidence: [src/dynamics/solver/solver_body/mod.rs · SolverBody / SolverBodies — stored contiguously for awake, active bodies](https://github.com/avianphysics/avian/blob/85e38751db4028363d02c683a8905da41f4edbaf/src/dynamics/solver/solver_body/mod.rs)
- Use in training: Keep a separate compact state array for hot loops and sync only at step start/end
- Pitfalls: Cost of ECS<->SolverBody copies before/after the solver (Prepare/Finalize)

