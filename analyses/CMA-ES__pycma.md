# CMA-ES/pycma

## Overview
Python reference implementation of CMA-ES (1.3k stars). The computation itself is NumPy; speed comes from (1) lowering per-generation linear-algebra cost, (2) reducing the number of evaluations, and (3) parallelizing evaluation. For training, it is a tool for HPO, reward weights and direct policy search.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| None (no numeric benchmark published) | - | Rastrigin "usually reaches the global optimum after 5 restarts" is a docstring statement |

## Techniques
1. **Lazy eigendecomposition**: `cma/sampler.py::GaussFullSampler.update_now`. The O(n³) `eigh` runs only every `lazy_update_gap` generations. The interval is set automatically from the learning rate by `1/(c1+cmu)/N/10` (evolution_strategy.py). Pitfall: if the interval is too large, the samples and C become inconsistent.
2. **Diagonal and low-rank covariance**: `CMA_diagonal` (diagonal for the first `100*N/sqrt(λ)` generations), `restricted_gaussian_sampler.py::GaussVkDSampler` C=D(I+VVᵀ)D, O(Nk²+k³). For high-dimensional policy search.
3. **Parallel evaluation**: `optimization_tools.py::EvalParallel2` (multiprocessing Pool `apply_async` + timeout), `interfaces.py::optimize(n_jobs=)`. The ask-tell structure makes parallelization easy.
4. **IPOP/BIPOP restarts**: `fmin2(restarts, incpopsize=2, bipop)`.
5. **lq-CMA surrogate model**: `fitness_models.py::SurrogatePopulation`: linear → diagonal → full quadratic regression, rank weighting, and the model ranking is trusted only when the model-vs-true Kendall τ is ≥ 0.85.
6. **Multiple termination criteria**: tolfun/tolfunhist/tolx/tolstagnation/tolxstagnation/tolconditioncov/tolfacupx/timeout.
7. **Mirrored sampling**: `CMA_mirrors`, selective with delay.

Use in training: for HPO where one training run is one evaluation, the combination of (5)+(3)+(6) cuts wall-clock time the most.

## Verification and measurement
- `cma/test.py` doctest (assert on an upper bound of the number of evaluations), BBOB benchmark functions, ERT/SP1 metrics (`optimization_tools.py`).

## Anti-patterns
- Parallelizing a cheap objective across processes is a loss (default n_jobs=0).

## Sources
- https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/sampler.py
- https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/evolution_strategy.py
- https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/fitness_models.py
- https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/restricted_gaussian_sampler.py
- https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/optimization_tools.py
