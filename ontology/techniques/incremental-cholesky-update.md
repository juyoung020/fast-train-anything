# Add pivots one at a time with block rank-1 updates of L and L^-1 (full recompute on failure) (`incremental-cholesky-update`)

- Category: `linear-algebra`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Add pivots one at a time with block rank-1 updates of L and L^-1 (full recomputation on failure)

## Cases

### [sandialabs/pyapprox](../../analyses/sandialabs__pyapprox.md)

- Evidence: [packages/pyapprox/src/pyapprox/util/linalg/incremental_cholesky.py · IncrementalCholeskyFactorization.add_pivot](https://github.com/sandialabs/pyapprox/blob/0d9acd97c61ba11b478f76059d01031eed6321c5/packages/pyapprox/src/pyapprox/util/linalg/incremental_cholesky.py), [packages/pyapprox/src/pyapprox/surrogates/gaussianprocess/fitters/incremental_fitter.py · incremental GP fit](https://github.com/sandialabs/pyapprox/blob/0d9acd97c61ba11b478f76059d01031eed6321c5/packages/pyapprox/src/pyapprox/surrogates/gaussianprocess/fitters/incremental_fitter.py), [packages/pyapprox/src/pyapprox/util/linalg/pivoted_cholesky_numba.py · pivoted Cholesky numba version](https://github.com/sandialabs/pyapprox/blob/0d9acd97c61ba11b478f76059d01031eed6321c5/packages/pyapprox/src/pyapprox/util/linalg/pivoted_cholesky_numba.py)
- Use in training: In active learning and Bayesian optimization that add samples one at a time, keep the GP factorization with O(n^2) updates.
- Pitfalls: If L_22^2 <= 0 it warns and recomputes everything

