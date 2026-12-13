# HIPS/autograd analysis

- Commit 0d32db035f6f35d10030299379259d4316644d04 / 7.6k stars / MIT / relevance: partial

## Overview
The `primitive` wrapper traces NumPy function calls with Box to build a VJPNode graph, and `backward_pass` applies VJPs in topological order. There is no jit and the Python overhead is large, but classic patterns for reducing gradient cost are implemented cleanly.

## Speed claims
- `hessian_tensor_product`: for vectors, "roughly 4x" the time of the original function (docstring).

## Techniques
1. **checkpoint** (`differential_operators.py`): registers the original function as a primitive and reruns `make_vjp` in the VJP → no intermediate values stored.
2. **make_hvp**: builds the VJP of grad(fun) and reuses it for multiple HVPs at the same point.
3. **Fixed-point implicit differentiation** (`misc/fixed_points.py`): the backward pass also finds the adjoint solution by fixed-point iteration.
4. **odeint adjoint** (`scipy/integrate.py`): Froehlich 2017 augmented-state backward integration.
5. **asv benchmark**: separates trace/backprop/memory.

## Verification
- `test_util.check_grads`: finite-difference comparison.

## Anti-patterns
- Per-operation Python tracing is unsuitable for differentiating simulation loops with many small scalar operations (estimated). The modern alternative is JAX jit.

## Use in training
Long-rollout BPTT uses interval checkpoints, inner solves use implicit differentiation, and natural-gradient-style methods use an HVP cache.

## Sources
- https://github.com/HIPS/autograd/blob/0d32db035f6f35d10030299379259d4316644d04/autograd/differential_operators.py
- https://github.com/HIPS/autograd/blob/0d32db035f6f35d10030299379259d4316644d04/autograd/misc/fixed_points.py
- https://github.com/HIPS/autograd/blob/0d32db035f6f35d10030299379259d4316644d04/autograd/scipy/integrate.py
- https://github.com/HIPS/autograd/blob/0d32db035f6f35d10030299379259d4316644d04/autograd/core.py
- https://github.com/HIPS/autograd/blob/0d32db035f6f35d10030299379259d4316644d04/benchmarks/bench_core.py
