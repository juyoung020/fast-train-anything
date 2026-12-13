# Gramians via low-rank squared Smith iteration + SVD truncation, balanced truncation ROM (`low-rank-squared-smith-balancing`)

- Category: `model-reduction`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`
- Repositories: 1

Also known as: Gramians via low-rank squared Smith iteration + SVD truncation; balanced truncation ROM

## Cases

### [ImperialCollegeLondon/sharpy](../../analyses/ImperialCollegeLondon__sharpy.md)

- Evidence: [sharpy/rom/utils/librom.py · low_rank_smith](https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/rom/utils/librom.py), [sharpy/rom/utils/librom.py · balreal_iter](https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/rom/utils/librom.py), [sharpy/rom/utils/librom.py · balfreq (frequency-limited balancing, Gauss-Legendre weights)](https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/rom/utils/librom.py)
- Use in training: Reduce large linearized aeroelastic/flow models to ROMs of tens of states for RL env steps or MPC prediction models.
- Pitfalls: Smith without SVD grows matrices exponentially (code blocks it with NameError)
- Pitfalls: convergence check 'Zk' (max increment) is cheap but looser than 'res' (residual)

```
Zright = np.dot(AT, Zk)
AT = np.dot(AT, AT)          # squared Smith: A^(2^k)
Zk = np.concatenate((Zk, Zright), axis=1)
U, sv, Vh = scalg.svd(Zk, full_matrices=False)   # cheap SVD truncation
Zk = np.dot(Ut, np.diag(svt))
```

