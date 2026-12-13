# NeuroDiffGym/neurodiffeq analysis (relevance: partial)
PyTorch neural-network differential-equation solver. Commit `df47923`. No speed claims.

## Techniques
1. **Hard-constraint reparametrization** `neurodiffeq/conditions.py::IVP.enforce` etc.: the condition loss is removed with `u0 + (1-e^{-(t-t0)})·N(t)`.
2. **Jittered collocation** `generators.py::Generator1D`: uniform/Chebyshev spacing + spacing/4 normal noise.
3. **Hypersolver** `hypersolver/hypersolver.py`: an FCNN (32,32) learns the local error of a low-order large-step integrator, normalized by `h^(p+1)`, and corrects it at solve time.

## Use in training
Enforce output constraints by structure, and cut step cost with a large simulation dt + a learned correction.

## Anti-patterns
`DiscreteSolution1D.__call__` double Python loop interpolation.

## Sources
- https://github.com/NeuroDiffGym/neurodiffeq/blob/df47923878f39377bd45922a0654f79849488452/neurodiffeq/conditions.py
- https://github.com/NeuroDiffGym/neurodiffeq/blob/df47923878f39377bd45922a0654f79849488452/neurodiffeq/generators.py
- https://github.com/NeuroDiffGym/neurodiffeq/blob/df47923878f39377bd45922a0654f79849488452/neurodiffeq/hypersolver/hypersolver.py
