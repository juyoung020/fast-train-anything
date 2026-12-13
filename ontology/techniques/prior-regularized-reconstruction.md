# Reconstruction regularized by a singular-value prior + noise (`prior-regularized-reconstruction`)

- Category: `linear-algebra`
- Bottleneck: `ill-conditioning`
- Repositories: 1

## Cases

### [dynamicslab/pysensors](../../analyses/dynamicslab__pysensors.md)

- Evidence: [pysensors/reconstruction/_sspor.py · SSPOR.predict / _regularized_reconstruction (prior_cov = 1/prior**2)](https://github.com/dynamicslab/pysensors/blob/65400cd12e2f2b79e8a24d16852dd1371c14aa4e/pysensors/reconstruction/_sspor.py)
- Use in training: Stable state estimation even with fewer sensors than basis modes (state reconstructor for partially observed RL).
- Pitfalls: noise defaults to the prior mean — over/under-regularizes if it differs from real sensor noise

