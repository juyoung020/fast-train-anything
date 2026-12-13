# MVector sized by panel count as type parameter + LazyBufferCache preallocation (`static-size-preallocated-buffers`)

- Category: `memory-layout`
- Bottleneck: `memory-bandwidth`, `tail-latency`
- Repositories: 1

Also known as: MVector with the panel count as a type parameter + LazyBufferCache preallocation

## Cases

### [OpenSourceAWE/VortexStepMethod.jl](../../analyses/OpenSourceAWE__VortexStepMethod.jl.md)

- Evidence: [src/solver.jl · Solver{P, U, T} (MVector{P,T} buffers, PreallocationTools.LazyBufferCache)](https://github.com/OpenSourceAWE/VortexStepMethod.jl/blob/07c49672b5aac6a45081fd52daae239080a23df3/src/solver.jl)
- Use in training: Use compile-time-constant-size arrays for fixed-size state and a lazy cache for buffers of other element types such as dual numbers.
- Pitfalls: A different panel count P is a new type -> recompilation

