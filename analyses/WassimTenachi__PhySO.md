# WassimTenachi/PhySO

## Overview
Symbolic regression that respects physical units (Φ-SO). An RNN generates formula tokens → executed on data → reward → risk-seeking policy gradient. Unit and grammar priors enter as action masks, blocking invalid candidates at the source. The sample-efficiency techniques of exploration-type RL are the material. relevance: partial.

## Speed claims
None (only qualitative notes such as config0 "Light and fast").

## Techniques
1. **Risk-seeking elite policy gradient** (risk-seeking-elite-policy-gradient, new): `learn/learn.py`: `n_keep = risk_factor*batch_size`, only the top is trained.
2. **Prior action mask** (grammar-prior-action-masking, new): `physym/prior.py` `PhysicalUnitsPrior` etc. `PriorCollection`.
3. **Batched L-BFGS constant fitting** (batched-lbfgs-free-constants, new): `free_const.py`: n_steps=30, tol=1e-10 (a time cap on wrong formulas).
4. **Stack execution** (stack-postfix-program-execution, new): `execute.py`: tokens on a reverse stack, vectorized with torch along the data axis.
5. **Automatic parallel-mode decision** (parallel-mode-availability-check, new): `batch_execute.py`: states "parallel is usually slower", default False.

## Anti-patterns
- The communication cost of process parallelism exceeds the work (admitted by the code itself).

## Sources
- https://github.com/WassimTenachi/PhySO/blob/bfbfa88d5def09d3d0cd47f3e2252b5a25836721/physo/learn/learn.py
- https://github.com/WassimTenachi/PhySO/blob/bfbfa88d5def09d3d0cd47f3e2252b5a25836721/physo/physym/prior.py
- https://github.com/WassimTenachi/PhySO/blob/bfbfa88d5def09d3d0cd47f3e2252b5a25836721/physo/physym/free_const.py
- https://github.com/WassimTenachi/PhySO/blob/bfbfa88d5def09d3d0cd47f3e2252b5a25836721/physo/physym/execute.py
- https://github.com/WassimTenachi/PhySO/blob/bfbfa88d5def09d3d0cd47f3e2252b5a25836721/physo/physym/batch_execute.py
