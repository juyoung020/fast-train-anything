# Differentiate local node/edge physics with forward AD (small Dual) and assemble additively into the global sparse Jacobian (`local-ad-sparse-assembly`)

- Category: `differentiation`
- Bottleneck: `algorithmic-complexity`, `developer-time`
- Repositories: 1

Also known as: Differentiate node and edge local physics functions with forward AD (small Dual) and assemble additively into the global sparse Jacobian

## Cases

### [WIAS-PDELib/VoronoiFVM.jl](../../analyses/WIAS-PDELib__VoronoiFVM.jl.md)

- Evidence: [src/vfvm_assembly.jl · ResJacEvaluator (rea_evaluator, stor_evaluator), asm_jac / _addnz](https://github.com/WIAS-PDELib/VoronoiFVM.jl/blob/0e89c506fe5e16a9313599b26735a85ffc9e140e/src/vfvm_assembly.jl), [src/vfvm_system.jl · AutoSparse(AutoForwardDiff(); sparsity_detector = ..., coloring_algorithm = GreedyColoringAlgorithm())](https://github.com/WIAS-PDELib/VoronoiFVM.jl/blob/0e89c506fe5e16a9313599b26735a85ffc9e140e/src/vfvm_system.jl)
- Use in training: In differentiable simulators, instead of global AD, use local kernel-level forward AD + sparse assembly to tie Jacobian cost to the local size.
- Pitfalls: A global generic operator needs sparsity detection (Tracer or user-supplied) + greedy coloring.

