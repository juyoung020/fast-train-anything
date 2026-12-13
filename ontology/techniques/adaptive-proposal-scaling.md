# Auto-tune proposal covariance by acceptance rate (`adaptive-proposal-scaling`)

- Category: `convergence-control`
- Bottleneck: `sample-efficiency`
- Repositories: 1

Also known as: Automatically tune the proposal covariance by acceptance rate

## Cases

### [nasa/SMCPy](../../analyses/nasa__SMCPy.md)

- Evidence: [smcpy/mcmc/vector_mcmc.py · VectorMCMC.smc_metropolis](https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/mcmc/vector_mcmc.py), [smcpy/smc/mutator.py · Mutator.mutate (proposal from the particle-weighted covariance)](https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/smc/mutator.py)
- Use in training: Automatically adjust evolution-strategy and exploration-noise width by accept/improve ratio (same family as the 1/5 rule)
- Pitfalls: If the covariance is not PSD, eigenvalues are clipped to 0 and it is rebuilt (_ensure_psd_cov_and_do_chol_decomp)

```
if num_accepted < inputs.shape[0] * 0.3: cov = cov * 1 / 5
if num_accepted > inputs.shape[0] * 0.7: cov = cov * 2
```

