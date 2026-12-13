# Pure function auto-tuning the proximal (trust-region) weight from the actual/predicted reduction ratio in 4 bands (`acceptance-ratio-trust-region-autotune`)

- Category: `convergence-control`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: Auto-adjust the proximal (trust-region) weight as a pure function over 4 ranges of actual/predicted reduction ratio

## Cases

### [OpenSCvx/OpenSCvx](../../analyses/OpenSCvx__OpenSCvx.md)

- Evidence: [openscvx/algorithms/autotuner/adaptive_proximal_weight.py · AdaptiveProximalWeight](https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/openscvx/algorithms/autotuner/adaptive_proximal_weight.py), [openscvx/algorithms/autotuner/acceptance_ratio.py · AcceptanceRatioAutotuner](https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/openscvx/algorithms/autotuner/acceptance_ratio.py), [openscvx/algorithms/scvx/penalized_trust_region.py · PenalizedTrustRegion (ep_tr=1e-4, ep_vc=1e-8)](https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/openscvx/algorithms/scvx/penalized_trust_region.py)
- Use in training: The same structure (grow/shrink by the actual/predicted improvement ratio, with upper and lower bounds) applies to learning-rate and KL trust-region adjustment
- Pitfalls: The weight update must be a pure function over the AlgorithmState pytree to work inside while_loop

```
gamma_1=2.0, gamma_2=0.5, eta_0=1e-2, eta_1=1e-1, eta_2=0.8,
lam_prox_min=1e-3, lam_prox_max=1e4
```

