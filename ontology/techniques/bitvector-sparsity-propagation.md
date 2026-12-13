# Propagate dependency (sparsity) with 64 directions packed in one 64-bit integer; refine large problems from coarse blocks (`bitvector-sparsity-propagation`)

- Category: `differentiation`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Propagate dependencies (sparsity) with 64 directions packed in one 64-bit integer; large problems refine from coarse blocks

## Cases

### [casadi/casadi](../../analyses/casadi__casadi.md)

- Evidence: [casadi/core/function_internal.cpp · FunctionInternal::get_jac_sparsity_gen (bvec_size, nsweep), get_jac_sparsity_hierarchical](https://github.com/casadi/casadi/blob/5bc2c4b99eb5253c74c45b10a0943359143ab867/casadi/core/function_internal.cpp)
- Use in training: Compute the Jacobian sparsity pattern once cheaply, then fix the structure for later differentiation and linear systems.

