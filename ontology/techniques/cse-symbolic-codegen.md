# Common subexpression elimination at function generation (cse option, N log N), then evaluate or generate code (`cse-symbolic-codegen`)

- Category: `codegen`
- Bottleneck: `algorithmic-complexity`, `instruction-throughput`
- Repositories: 3

Also known as: Common subexpression elimination at function creation (cse option, N log N) before evaluation and codegen / Common-subexpression elimination of YAML inline model expressions with casadi.cse / Extract common subexpressions into temporaries with SymPy cse before generation to cut operation count

## Cases

### [casadi/casadi](../../analyses/casadi__casadi.md)

- Evidence: [casadi/core/sx_function.cpp · SXFunction::init (cse_opt -> out_ = cse(out_))](https://github.com/casadi/casadi/blob/5bc2c4b99eb5253c74c45b10a0943359143ab867/casadi/core/sx_function.cpp)
- Use in training: When building dynamics/reward expressions symbolically, remove duplicate terms to cut generated-kernel op counts.

### [meco-group/impact](../../analyses/meco-group__impact.md)

- Evidence: [impact/mpc.py · MPC.add_model (res = casadi.cse([model_res[k] for k in keys]))](https://github.com/meco-group/impact/blob/f658034303766f73b92fe3517a38b0f7e50bb945/impact/mpc.py)
- Use in training: Before lowering symbolically defined dynamics and reward expressions to generated kernels, apply CSE once over all outputs to remove duplicate computation.

```
keys = model_res.keys()
res = casadi.cse([model_res[k] for k in keys])
```

### [pydy/pydy](../../analyses/pydy__pydy.md)

- Evidence: [pydy/codegen/matrix_generator.py · MatrixGenerator._generate_cse (sm.cse(exprs, symbols=gen))](https://github.com/pydy/pydy/blob/401afb3ef036bb6ee778de51c2e3a2935512fe95/pydy/codegen/matrix_generator.py)
- Use in training: Cut the arithmetic of generated kernels to lower register and instruction counts.
- Pitfalls: cse=True is required to use the symbolic LU (the code raises ValueError)

```
self.subexprs, simplified_exprs = sm.cse(exprs, symbols=gen)
```

