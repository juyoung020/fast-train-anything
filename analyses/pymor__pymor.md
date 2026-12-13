# pymor/pymor

## Overview
A model order reduction (MOR) Python library. On top of operator and vector-array abstractions, it implements POD/HAPOD, reduced-basis (RB) greedy, empirical interpolation (EI/DEIM), balanced truncation, IRKA, Loewner, residual error estimation, and randomized linear algebra. The core mathematics for "making expensive simulation cheap enough to put in a training loop". relevance: core.

## Speed claims
None (the repository itself publishes no numbers).

## Techniques
1. **Offline/online projection** (offline-online-projection, new): `algorithms/projection.py` `project`/`ProjectRules`, `preassemble.py`. Affinely decomposed operators are projected onto the basis in advance.
2. **EI/DEIM + restricted operator** (empirical-interpolation-restricted-op, new): `algorithms/ei.py` `ei_greedy`/`deim`, `operators/ei.py` `EmpiricalInterpolatedOperator.apply`: evaluate only the interpolation DOFs and the source DOFs they depend on.
3. **Weak greedy** (weak-greedy-error-estimator, new): `greedy.py` `weak_greedy`/`rb_greedy`, termination by atol, rtol and max_extensions.
4. **Residual error estimation** (residual-riesz-error-estimate, new): `reductors/residual.py` `ResidualReductor`.
5. **HAPOD** (hierarchical-approximate-pod, new): `algorithms/hapod.py` asynchronous POD at tree nodes.
6. **Randomized range finding** (randomized-svd-subspace-iteration): `rand_la.py` `RandomizedRangeFinder(power_iterations)`.
7. **Cache** (persistent-disk-result-cache): `core/cache.py` memory/disk/persistent regions, `PYMOR_CACHE_DISABLE`.
8. **Worker pool** (worker-pool-scatter, new): `pool.push`/`scatter_list`, MPI and ipyparallel.

## Use in training
To use high-fidelity PDE, structure and flow simulations as RL environments: collect snapshots → (HA)POD basis → offline projection of affine terms + DEIM for nonlinear terms → judge surrogate trust with the error estimator.

## Verification
- `src/pymortests` pytest.

## Sources
- https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/algorithms/ei.py
- https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/operators/ei.py
- https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/algorithms/greedy.py
- https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/algorithms/hapod.py
- https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/core/cache.py
- https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/reductors/residual.py
