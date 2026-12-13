# Log-domain weights with log-sum-exp (`log-sum-exp-weights`)

- Category: `precision`
- Bottleneck: `numerical-drift`
- Repositories: 1

Also known as: Log-domain weights and log-sum-exp

## Cases

### [nasa/SMCPy](../../analyses/nasa__SMCPy.md)

- Evidence: [smcpy/smc/particles.py · Particles._logsum](https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/smc/particles.py)
- Use in training: Compute importance weights and softmax normalization in the log domain to prevent underflow
- Pitfalls: Sorts every time (O(N log N)) - unnecessary cost since only the max is needed (inferred)

