# Swap function-evaluation parallel backends (joblib, futures, mpire) via a protocol (`pluggable-parallel-eval-backend`)

- Category: `cpu-parallel`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Swap the function-evaluation parallel backend (joblib, futures, mpire) via a protocol

## Cases

### [sandialabs/pyapprox](../../analyses/sandialabs__pyapprox.md)

- Evidence: [packages/pyapprox/src/pyapprox/interface/parallel/joblib_backend.py · JoblibBackend(n_jobs=-1, prefer='processes')](https://github.com/sandialabs/pyapprox/blob/0d9acd97c61ba11b478f76059d01031eed6321c5/packages/pyapprox/src/pyapprox/interface/parallel/joblib_backend.py), [packages/pyapprox/src/pyapprox/interface/parallel/factory.py · backend factory](https://github.com/sandialabs/pyapprox/blob/0d9acd97c61ba11b478f76059d01031eed6321c5/packages/pyapprox/src/pyapprox/interface/parallel/factory.py)
- Use in training: Keep the part that sends simulation-evaluation batches to a process pool swappable so the same code runs on notebooks and clusters.

