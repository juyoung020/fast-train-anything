# nasa/SMCPy analysis

## Overview
A Sequential Monte Carlo (SMC) Bayesian calibration package made at NASA Langley HPCI. If the user writes `model(params)` to take a (particle, parameter) array, all particles are evaluated at once. Parallelization is numpy vectorization or mpi4py. commit 0dac0a7.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| None | - | The README only mentions "Parallelization through either numpy vectorization or mpi4py" |

## Techniques
1. **Batch particle evaluation + masked acceptance**: `smcpy/mcmc/vector_mcmc.py` `_perform_mcmc_step`. Proposal, prior and likelihood are all computed as matrices and accepted with `np.where(rejected, inputs, new_inputs)`. In training, bundle candidate parameters along an individual axis and simulate at once.
2. **Skipping evaluation of zero-prior candidates**: `_eval_log_like_if_prior_nonzero`: candidates outside the bounds are excluded from the expensive likelihood evaluation. Pitfall: only the remaining rows are evaluated, so the batch size changes (risk of recompilation on a jit backend, estimated).
3. **MPI only for model evaluation**: `parallel_vector_mcmc.py` `model_wrapper`: `array_split → scatter → model → allgather`. Random numbers and proposals use a `rank_zero_output_only` decorator on rank 0 only.
4. **ESS-based adaptive tempering**: `samplers.py` `AdaptiveSampler.optimize_step`: go straight to φ=1 if possible, otherwise find with `scipy.optimize.bisect` the φ where ESS = target·N. `required_phi_list` guarantees the φ that must be passed, `min_dphi` lower bound.
5. **Time-budget schedule**: `FixedTimeSampler`: extrapolates the time two stages ahead from the previous stage's time, jumps to φ=1 if it is likely to exceed 95 % of the budget, and from 80 % raises log φ by linear interpolation. `MaxStepSampler` is a version with an upper bound on the number of stages.
6. **Proposal width from acceptance rate**: `smc_metropolis`: cov/5 if acceptance < 30 %, cov×2 if > 70 %. The proposal covariance is the particle-weighted covariance (`Mutator.mutate`). If not PSD, negative eigenvalues are set to 0 in the Higham manner.
7. **Log weights + stratified resampling**: `particles.py` `_logsum`, `resampler_rngs.py` `stratified`.
8. **HDF5 stage checkpoints**: `utils/storage.py` `HDF5Storage`, the φ sequence is restored on restart.

## Verification and measurement
pytest unit and integration tests (`tests/integration/test_parallel_evaluate.py` parallel = serial comparison), a Geweke diagnostic utility. No benchmarks.

## Anti-patterns
- `_logsum` sorts everything instead of taking the max.
- The time-budget extrapolation assumes that the cost per stage is constant.

## Sources
- https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/smc/samplers.py
- https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/mcmc/vector_mcmc.py
- https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/mcmc/parallel_vector_mcmc.py
- https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/smc/particles.py
- https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/resampler_rngs.py
