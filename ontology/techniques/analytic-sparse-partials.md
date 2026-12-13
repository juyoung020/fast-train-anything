# Predeclare sparse partial derivative patterns (rows/cols) + remove duplicate indices (`analytic-sparse-partials`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`, `wallclock-eval-cost`
- Repositories: 2

Also known as: Analytic partials + sparsity pattern (rows/cols) declaration per component / Predeclare the sparse partial pattern (rows/cols) + remove duplicate indices

## Cases

### [mdolab/OpenAeroStruct](../../analyses/mdolab__OpenAeroStruct.md)

- Evidence: [openaerostruct/aerodynamics/eval_mtx.py · EvalVelMtx.setup (declare_partials rows/cols, duplicate_jac_entry_idx removal)](https://github.com/mdolab/OpenAeroStruct/blob/011f43c8b79af91c1bbb50e27b0a242b8f5f1b98/openaerostruct/aerodynamics/eval_mtx.py), [openaerostruct/structures/fem.py · FEM.setup (ny×12×12 block-stiffness rows/cols cache, vec_size batching) / assemble_CSC_K](https://github.com/mdolab/OpenAeroStruct/blob/011f43c8b79af91c1bbb50e27b0a242b8f5f1b98/openaerostruct/structures/fem.py)
- Use in training: Declaring a differentiable sim's Jacobian as block-sparse COO reduces memory and assembly cost compared with dense.
- Pitfalls: Pattern assembly is complicated, such as flipping the y index for a symmetric wing - tests are essential

### [mdolab/openconcept](../../analyses/mdolab__openconcept.md)

- Evidence: [openconcept/atmospherics/temperature_comp.py · compute_partials](https://github.com/mdolab/openconcept/blob/6351bf43591c7e680418d349eafbaca747baaee1/openconcept/atmospherics/temperature_comp.py), [openconcept/utilities/math/integrals.py · multistep_integrator (partials=True)](https://github.com/mdolab/openconcept/blob/6351bf43591c7e680418d349eafbaca747baaee1/openconcept/utilities/math/integrals.py)
- Use in training: In policy optimization over differentiable sims, cut gradient cost with analytic/sparse Jacobians instead of FD
- Pitfalls: Hand-derived partials are easy to get wrong without checks such as check_partials

