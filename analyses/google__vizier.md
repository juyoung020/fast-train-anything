# google/vizier

## Overview
The open-source version of Google Vizier. The default designer VizierGPBandit uses a JAX GP (ARD multiple restarts, ensemble) + vectorized Eagle (firefly) acquisition optimization. Performance devices: shape-bucket padding to suppress jit recompilation, jitting the whole acquisition optimization loop with lax.fori_loop, GP prediction precomputation, and prior-GP transfer learning.

## Techniques
1. **Shape-bucket padding (shape-bucket-padding)**: the number of trials and feature dimensions are padded to 2^k or multiples of 10 + mask. No recompilation each time one trial is added.
2. **Vectorized acquisition optimization (vectorized-acquisition-local-search)**: suggest (batch 25) → score → update inside a fori_loop, up to 75,000 evaluations. Padded dimensions are masked to 0 at every step.
3. **ARD multiple restarts + ensemble (multistart-lhs-hyperparam)**.
4. **Prediction precomputation (gp-predictive-precompute)**: `eqx.filter_jit(model.precompute_predictive)`.
5. **Transfer learning (warm-start-hpo-from-previous-trials)**: prior GP + residual GP, combine_predictions_with_aux.
6. **Seed trials (space-filling-initial-design)**: center point → quasi-random.

## Use in training
Apply the bucket padding + mask pattern as is to all code that jits growing arrays (replay buffer size, variable number of entities).

## Sources
- https://github.com/google/vizier/blob/e2831ef6b072508e2943fee447198cc7dc7b57a9/vizier/pyvizier/converters/padding.py
- https://github.com/google/vizier/blob/e2831ef6b072508e2943fee447198cc7dc7b57a9/vizier/_src/algorithms/optimizers/vectorized_base.py
- https://github.com/google/vizier/blob/e2831ef6b072508e2943fee447198cc7dc7b57a9/vizier/_src/algorithms/designers/gp_bandit.py
- https://github.com/google/vizier/blob/e2831ef6b072508e2943fee447198cc7dc7b57a9/vizier/_src/algorithms/designers/gp/transfer_learning.py
