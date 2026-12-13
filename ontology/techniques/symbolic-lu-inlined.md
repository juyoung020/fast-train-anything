# Solve mass-matrix system M x = F with symbolic LU unrolled into C code (no numeric solve per step) (`symbolic-lu-inlined`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `python-overhead`
- Repositories: 1

Also known as: Solve the mass-matrix linear system M x = F with a symbolic LU and unroll it into C code (removing the numerical solve every step)

## Cases

### [pydy/pydy](../../analyses/pydy__pydy.md)

- Evidence: [pydy/codegen/ode_function_generators.py · _cythonize_symbolic_lusolve, _CSymbolicLinearSolveGenerator, linear_sys_solver='sympy:LU|CH|CRAMER'](https://github.com/pydy/pydy/blob/401afb3ef036bb6ee778de51c2e3a2935512fe95/pydy/codegen/ode_function_generators.py)
- Use in training: For low-DOF robots, making the mass-matrix inversion a constant-size branch-free C expression is well suited to drop straight into a per-thread-entity GPU kernel.
- Pitfalls: Only the cython generator supports it, and symbolic expressions explode with many degrees of freedom

