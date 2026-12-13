# lululxvi/deepxde analysis

- Commit 01a6e087953a2587313c42b4805a0ddcd42df1b5 / 4.5k stars / LGPL-2.1 / relevance: core

## Overview
Provides PINN, hPINN, DeepONet, MIONet, multi-fidelity NNs and more on 5 tensor backends. The speed-related core is "compute fewer derivatives" (lazy and cached Jacobian, ZCS) and "converge more in the same steps" (RAR adaptive sampling, Adam→L-BFGS, NNCG).

## Speed claims
No numeric claims in the repository (ZCS only cites arXiv 2311.00860).

## Techniques
1. **Lazy cached Jacobian** (`gradients/jacobian.py`): J[i,j] only when needed, instances reused per (ys,xs) pair. PyTorch initializes every iteration (to prevent leaks).
2. **ZCS** (`zcs/gradient.py` `LazyGrad`): derivatives with respect to z of ω = Σ u·a are cached starting from low orders (`cached_omega_grads`): differentiate with respect to a scalar shift instead of the whole coordinate batch.
3. **RAR/resampling** (`callbacks.py` `PDEPointResampler`).
4. **Adam→L-BFGS** (`model.compile`, tfp/scipy optimizers).
5. **NNCG** (`optimizers/pytorch/nncg.py`): PCG + Armijo using a randomized Nyström approximated Hessian as the preconditioner.
6. **Automatic XLA jit** (`config.py`: on if a GPU exists), JAX `@jax.jit` training step.
7. **Horovod weak scaling**.
8. **Low-discrepancy sampling** (Hammersley/Sobol/Halton/LHS).

## Verification
- tests/ per backend. No quantitative benchmarks.

## Anti-patterns
- Memory leak when reusing the PyTorch Jacobian cache (comment).

## Use in training
For training with physics losses (PINN auxiliary losses, differentiable-simulation surrogates): shrink the graph with derivative caching and ZCS, resample high-error regions, and finish deterministic losses with L-BFGS/NNCG.

## Sources
- https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/gradients/jacobian.py
- https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/zcs/gradient.py
- https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/optimizers/pytorch/nncg.py
- https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/config.py
- https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/callbacks.py
