# Convert expression trees into topologically sorted flat instruction arrays (op,i0,i1,i2) evaluated by one switch loop (`flat-instruction-tape-eval`)

- Category: `kernel-structure`
- Bottleneck: `cache-miss`, `python-overhead`
- Repositories: 1

Also known as: Convert the expression tree to a topologically sorted flat instruction array (op,i0,i1,i2) and evaluate numerically with one switch loop

## Cases

### [casadi/casadi](../../analyses/casadi__casadi.md)

- Evidence: [casadi/core/sx_function.cpp · SXFunction::eval (for (auto&& e : algorithm_) switch(e.op))](https://github.com/casadi/casadi/blob/5bc2c4b99eb5253c74c45b10a0943359143ab867/casadi/core/sx_function.cpp)
- Use in training: Instead of dynamic graph traversal, repeatedly execute a once-flattened instruction sequence to eliminate object and pointer chasing.
- Pitfalls: Interpreter switch-branch cost — fast path is code generation

