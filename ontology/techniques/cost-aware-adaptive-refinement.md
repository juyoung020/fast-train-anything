# Sparse-grid adaptive refinement priority = surplus / per-point cost (`cost-aware-adaptive-refinement`)

- Category: `surrogate-optimization`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Sparse-grid adaptive refinement priority = surplus / cost per point

## Cases

### [sandialabs/pyapprox](../../analyses/sandialabs__pyapprox.md)

- Evidence: [packages/pyapprox/src/pyapprox/surrogates/sparsegrids/adaptive_fitter.py · MultiFidelityAdaptiveSparseGridFitter (error_indicator, cost_model)](https://github.com/sandialabs/pyapprox/blob/0d9acd97c61ba11b478f76059d01031eed6321c5/packages/pyapprox/src/pyapprox/surrogates/sparsegrids/adaptive_fitter.py)
- Use in training: When building surrogates that mix fidelity levels with different evaluation costs, evaluate first where 'error reduction per unit cost' is large.
- Pitfalls: L2GlobalSurplusIndicator has a dilution problem in separable refinement (docstring)

