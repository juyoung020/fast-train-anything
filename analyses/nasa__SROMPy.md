# nasa/SROMPy

## Overview
Stochastic reduced-order model (SROM): approximates the input probability vector with m weighted samples, runs the model only on those samples, and gets output statistics and a surrogate (`SROMSurrogate`).

## Speed claims
None.

## Techniques
1. **SROM approximation**: `srom/SROM.py`, objective function `optimize/ObjectiveFunction.py` (moment, CDF and correlation weighted error).
2. **Analytic gradients**: `optimize/Gradient.py`, SSE only.
3. **MPI multistart**: `Optimizer.__run_optimization_loop`: rank seeds, trials per CPU, gather the best.
4. **Sequential/joint optimization**: `joint_opt` flag.

Use in training: represent the domain-randomization distribution with a few weighted samples.

## Sources
- https://github.com/nasa/SROMPy/blob/23496163d4f7eae4a09491c93165f3843f73c8ea/SROMPy/optimize/Optimizer.py
- https://github.com/nasa/SROMPy/blob/23496163d4f7eae4a09491c93165f3843f73c8ea/SROMPy/optimize/Gradient.py
- https://github.com/nasa/SROMPy/blob/23496163d4f7eae4a09491c93165f3843f73c8ea/SROMPy/srom/SROM.py
