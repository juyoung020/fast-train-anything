# Maximize the SMBO acquisition only over sampled candidates (default random 1,000,000, max_sample_size) instead of the full grid (`candidate-subsampling-acquisition`)

- Category: `surrogate-optimization`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Maximize the SMBO acquisition function only over sampled candidates (default random 1,000,000, max_sample_size) instead of the full grid

## Cases

### [gfo-project/Gradient-Free-Optimizers](../../analyses/gfo-project__Gradient-Free-Optimizers.md)

- Evidence: [src/gradient_free_optimizers/optimizers/smb_opt/smbo.py · SMBO.__init__ (sampling, max_sample_size)](https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/src/gradient_free_optimizers/optimizers/smb_opt/smbo.py)
- Use in training: In high-dimensional HPO, cap proposal cost by restricting acquisition maximization to a candidate subsample.
- Pitfalls: With many candidates, surrogate prediction cost dominates each iteration (inferred)

```
max_sample_size : int, default=10000000
    Maximum number of positions to consider for sampling.
self.sampling = sampling if sampling is not None else {"random": 1000000}
```

