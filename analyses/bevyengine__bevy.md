# bevyengine/bevy

## Overview
A Rust ECS game engine. Not directly related to training, but a textbook of data-oriented design for "quickly updating many entities on the CPU". relevance: partial.

## Speed claims
None (benchmarks are for criterion comparison).

## Techniques
1. **Archetype tables (SoA)**: `crates/bevy_ecs/src/storage/mod.rs`: Tables = column-contiguous, SparseSets = frequent insertion/removal.
2. **Contiguous-slice iteration + AVX2** (contiguous-slice-iteration, new): `benches/.../iter_simple_contiguous_avx2.rs`.
3. **Access-conflict bitset parallel scheduling** (access-conflict-parallel-scheduler, new): `schedule/executor/multi_threaded.rs`.
4. **par_iter batching strategy** (batching-strategy-par-iter, new): `batching.rs`.
5. **Fixed timestep** (fixed-timestep-accumulator): `bevy_time/src/fixed.rs`.

## Use in training
- CPU multi-agent simulation parallelizes automatically with per-field arrays + table-wise slice kernels + per-stage read/write declarations.

## Sources
- https://github.com/bevyengine/bevy/blob/3818d2003a0f3f1ac4b7ed188a60995cbccfcfcc/crates/bevy_ecs/src/storage/mod.rs
- https://github.com/bevyengine/bevy/blob/3818d2003a0f3f1ac4b7ed188a60995cbccfcfcc/benches/benches/bevy_ecs/iteration/iter_simple_contiguous_avx2.rs
- https://github.com/bevyengine/bevy/blob/3818d2003a0f3f1ac4b7ed188a60995cbccfcfcc/crates/bevy_ecs/src/schedule/executor/multi_threaded.rs
- https://github.com/bevyengine/bevy/blob/3818d2003a0f3f1ac4b7ed188a60995cbccfcfcc/crates/bevy_ecs/src/batching.rs
