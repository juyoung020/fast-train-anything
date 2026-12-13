# PINA-org/PINA analysis (relevance: partial)
PyTorch Lightning-based PINN and neural operator framework. Commit `cd5143b`. No speed claims.

## Techniques
1. **R3 resampling** `pina/_src/callback/refinement/r3_refinement.py::R3Refinement.sample`: keep points with above-average residual + new random points for the rest, with the count fixed. Training: a curriculum that keeps initial conditions with a high failure rate.
2. **Gradient-norm loss weighting** `pina/_src/weighting/ntk_weighting.py`: EMA (alpha) of the ratio of ∥∇θL∥ per condition. Self-adaptive and RBA weights also exist (`self_adaptive_weighting.py`, `residual_based_attention_mixin.py`).
3. **fast_* hot paths** `pina/_src/core/operator.py`: grad/div/laplacian without checks. Vector outputs repeat autograd per component (watch the cost).
4. **Single-batch loader** `pina/_src/data/single_batch_data_loader.py`.

## Sources
- https://github.com/PINA-org/PINA/blob/cd5143bcc93e36525a7393e7bc64daedcddf8787/pina/_src/callback/refinement/r3_refinement.py
- https://github.com/PINA-org/PINA/blob/cd5143bcc93e36525a7393e7bc64daedcddf8787/pina/_src/weighting/ntk_weighting.py
- https://github.com/PINA-org/PINA/blob/cd5143bcc93e36525a7393e7bc64daedcddf8787/pina/_src/core/operator.py
