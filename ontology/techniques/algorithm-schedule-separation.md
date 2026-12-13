# Separate algorithm definition from execution schedule (tile, vectorize, parallel, compute_at, store_at) to try many schedules with unchanged accuracy… (`algorithm-schedule-separation`)

- Category: `codegen`
- Bottleneck: `compute-bound`, `correctness-risk`, `developer-time`
- Repositories: 2

Also known as: Separate the algorithm (proc) from schedule transforms and apply transform functions in sequence (repeat, sched_seq) / Separate the compute definition from the execution schedule (tile, vectorize, parallel, compute_at, store_at) to try many schedules of the same algorithm without accuracy changes

## Cases

### [exo-lang/exo](../../analyses/exo-lang__exo.md)

- Evidence: [src/exo/API_scheduling.py · scheduling primitives](https://github.com/exo-lang/exo/blob/defe17283d15553ca9d6ad70b2e9f4c22ff36ce2/src/exo/API_scheduling.py), [src/exo/stdlib/scheduling.py · repeat / sched_seq](https://github.com/exo-lang/exo/blob/defe17283d15553ca9d6ad70b2e9f4c22ff36ce2/src/exo/stdlib/scheduling.py)
- Use in training: Hand-schedule microkernels (GEMM inner loops) and emit C
- Pitfalls: Users must pick transforms themselves — no automatic search

### [halide/Halide](../../analyses/halide__Halide.md)

- Evidence: [src/BoundsInference.cpp · bounds_inference](https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/BoundsInference.cpp), [src/autoschedulers/adams2019/AutoSchedule.cpp · optimal_schedule](https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/autoschedulers/adams2019/AutoSchedule.cpp)
- Use in training: Write sim/preprocessing kernels as 'one set of math + several schedules' to swap CPU/GPU and tile sizes without ground-truth comparison
- Pitfalls: Schedules do not change results, but float reassociation (vectorized reduction rfactor) can change bitwise results

