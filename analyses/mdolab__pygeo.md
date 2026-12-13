# mdolab/pygeo analysis (relevance: partial)
Geometric design variables (FFD, CST, ESP, VSP) and constraint tools. Commit `c3dc89f`. No speed claims.

## Techniques
1. **Cached sparse full Jacobian** `pygeo/parameterization/DVGeo.py::totalSensitivity`: `JT[ptSetName]` is built once and invalidated with `zeroJacobians` when design variables change. `dI/dpt` for N objectives is done with `(N,-1) @ JT.T` at once, with MPI allreduce. The docstring: "if there are many, doing it all at once is faster".
2. **Full-chain complex-step verification** `isComplex`, `_complexifyCoef`.

## Use in training
For the part where the parameter→state mapping is linear (FFD), cache the Jacobian and batch the VJPs of several losses.

## Sources
- https://github.com/mdolab/pygeo/blob/c3dc89f78add0aa040e6647512a164c0c91076c3/pygeo/parameterization/DVGeo.py
