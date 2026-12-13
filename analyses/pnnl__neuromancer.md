# pnnl/neuromancer

## Overview
A PNNL framework tying together learning to optimize (L2O), differentiable predictive control (DPC), and neural ODE/Koopman/SINDy system identification in PyTorch. relevance: core (replacing MPC with a learned policy = speeding up the training loop).

## Speed claims
None.

## Techniques
### 1. List append + final stack (list-append-then-stack-rollout, new)
`src/neuromancer/system.py` `RolloutBuffers`:
> appending to a list is O(1), while concatenating onto a 3-d tensor reallocates and copies every step accumulated so far.
- Keeps the same read semantics as the old cat approach using offsets.

### 2. DPC (differentiable-predictive-control, new)
Policy node + model node rollout (`System.forward`) + `PenaltyLoss`.

### 3. Penalty/barrier loss (adaptive-penalty-update)
`loss.py` `PenaltyLoss`, `BarrierLoss` (log10, inverse, softexp, etc.).

### 4. Projection correction (gradient-projection-correction, new)
`modules/solvers.py` `GradientProjection`.

## Anti-patterns
- torch.cat accumulation at every step (old implementation).

## Sources
- https://github.com/pnnl/neuromancer/blob/3f71d76088711e181624d01d3063af38c5565260/src/neuromancer/system.py
- https://github.com/pnnl/neuromancer/blob/3f71d76088711e181624d01d3063af38c5565260/src/neuromancer/loss.py
- https://github.com/pnnl/neuromancer/blob/3f71d76088711e181624d01d3063af38c5565260/src/neuromancer/modules/solvers.py
