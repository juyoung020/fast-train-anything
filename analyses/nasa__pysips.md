# nasa/pysips analysis

- Commit 6fb2fc66ba03c791b3aae12076f4a7efcd087a46 / 16 stars / Python / relevance: partial

## Overview
NASA Langley's Bayesian symbolic regression. On top of SMC (smcpy) whose particles are expression graphs (bingo AGraph), it adds a Metropolis kernel with mutation and crossover proposals and scores expressions by the Laplace-approximated normalized marginal likelihood (NMLL). Rather than computational speedup, the techniques for "finishing within a budget" and memory management are useful.

## Speed claims
None.

## Techniques
1. **Store only the last generation** (`pysips/sampler.py` `_SingleStepStorage`): smcpy's default InMemoryStorage stacks num_particles AGraphs every generation, growing memory. Only the last step is kept and only the scalars phi and mutation_ratio are added to the history.
2. **Sampler choice by budget** (`_smc_call`): max_time → FixedTimeSampler, max_equation_evals → MaxStepSampler (evals // (particles × MCMC count)), and AdaptiveSampler if neither is given.
3. **Multistart constant optimization** (`laplace_nmll.py`): once with the current constants (warm start) + uniform [-5,5] random restarts, adopting the best NMLL.
4. **Tempering SMC**: phi is raised adaptively while the likelihood is introduced. Default 5000 particles × MCMC 10.
5. Checkpoints: interrupt-resume with PickleStorage.

## Verification
- tests/ in three layers (unit, integration, regression), a release gate with ci/release_gate.py.

## Anti-patterns
- Hacks library internals with `smc._mutator._compute_cov = False`.

## Use in training
For population-based search (ES, PBT), borrow as is the suppression of history memory, the two modes of wall-clock/evaluation budget, and warm start + a few restarts.

## Sources
- https://github.com/nasa/pysips/blob/6fb2fc66ba03c791b3aae12076f4a7efcd087a46/pysips/sampler.py
- https://github.com/nasa/pysips/blob/6fb2fc66ba03c791b3aae12076f4a7efcd087a46/pysips/laplace_nmll.py
- https://github.com/nasa/pysips/blob/6fb2fc66ba03c791b3aae12076f4a7efcd087a46/pysips/metropolis.py
