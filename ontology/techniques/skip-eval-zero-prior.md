# Skip model evaluation for candidates with zero prior (`skip-eval-zero-prior`)

- Category: `divergence`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Skip model evaluation for candidates with prior probability 0

## Cases

### [nasa/SMCPy](../../analyses/nasa__SMCPy.md)

- Evidence: [smcpy/mcmc/vector_mcmc.py · VectorMCMC._eval_log_like_if_prior_nonzero](https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/mcmc/vector_mcmc.py)
- Use in training: Before expensive sim evaluation, filter candidates with cheap validity checks (bounds, constraints) to cut evaluation count
- Pitfalls: Only the remaining rows are compressed for evaluation, so the batch size changes every time - could trigger recompilation on a jit backend (inferred)

```
pos_rows = self._row_has_nonzero_prior_probability(log_priors)
log_likes = np.zeros((log_priors.shape[0], 1))
if inputs[pos_rows].size != 0:
    log_likes[pos_rows] = self.evaluate_log_likelihood(inputs[pos_rows])
```

