# Stratified resampling (`stratified-resampling`)

- Category: `algo-selection`
- Bottleneck: `sample-efficiency`
- Repositories: 1

## Cases

### [nasa/SMCPy](../../analyses/nasa__SMCPy.md)

- Evidence: [smcpy/resampler_rngs.py · stratified](https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/resampler_rngs.py)
- Use in training: Low-variance resampling in prioritized replay and PBT selection

```
def stratified(mcmc_kernel, N):
    return 1 / N * (np.arange(N) + mcmc_kernel.rng.uniform(0, 1, N))
```

