# avianphysics/avian analysis

## Overview
Bevy ECS Rust rigid-body physics (2D/3D). Impulse solver + substeps + soft constraints, XPBD joints (optional), speculative collision + optional sweep CCD. commit 85e3875.

## Speed claims
None (the per-thread table in the README is an example of the output format, hardware not stated).

## Techniques
1. **Lock-free parallelism by graph coloring**: `src/dynamics/solver/constraint_graph.rs`: greedy edge coloring with 24 colors (the last = overflow, serial), constraints involving static bodies in the last 4 colors. `plugin.rs` `solve_contacts`: overflow first serially → per color `par_for_each(…, 64, …)`, and `get_pair_unchecked_mut` allows unsafe because coloring guarantees no overlap. → 0 locks and atomics.
2. **Serial/parallel threshold**: `src/utils.rs`: serial if there is 1 thread or the entity count < threshold (measured values for light work).
3. **Compressed SolverBody**: only awake dynamic and kinematic bodies in a contiguous array; static and sleeping ones are dummies.
4. **Substep pipeline**: velocity integration → warm start → biased solve → position integration → relaxation (no bias) → restitution → recording → impulse storage.
5. **Island sleeping**: `islands/sleeping.rs`.
6. **const-generic branch removal**: `solve_contacts::<USE_BIAS>`.

## Use in training
Do GPU contact solving with per-color batches instead of atomicAdd (also securing determinism), and a serial branch for small batches.

## Measurement
`benches` CLI: thread range × steps × iterations, mean/min ms/step, CSV.

## Sources
- https://github.com/avianphysics/avian/blob/85e38751db4028363d02c683a8905da41f4edbaf/src/dynamics/solver/constraint_graph.rs
- https://github.com/avianphysics/avian/blob/85e38751db4028363d02c683a8905da41f4edbaf/src/dynamics/solver/plugin.rs
- https://github.com/avianphysics/avian/blob/85e38751db4028363d02c683a8905da41f4edbaf/src/dynamics/solver/solver_body/mod.rs
- https://github.com/avianphysics/avian/blob/85e38751db4028363d02c683a8905da41f4edbaf/src/utils.rs
- https://github.com/avianphysics/avian/blob/85e38751db4028363d02c683a8905da41f4edbaf/benches/README.md
