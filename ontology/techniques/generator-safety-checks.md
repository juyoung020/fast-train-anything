# Hash and residual checks on generated code (`generator-safety-checks`)

- Category: `codegen`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Static sparse LU unrolling + residual checks; reverts to strictest checks when generated code hash changes

## Cases

### [ECLIPSE-AI4Science/gradsolve](../../analyses/ECLIPSE-AI4Science__gradsolve.md)

- Evidence: [gradsolve/cuda/_sparse_lu.py · static pivot-free sparse LU](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/_sparse_lu.py), [gradsolve/cuda/_lanes.py · residual checks](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/_lanes.py)
- Use in training: Track generated kernels by hash and automatically run strict validation when they change.

