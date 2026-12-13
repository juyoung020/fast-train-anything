# facebookresearch/optimizers (PyTorch Distributed Shampoo)

## Overview
Meta's implementation of Distributed Shampoo and GPA (Generalized Primal Averaging). Shampoo accumulates left and right Kronecker factors L=ΣGGᵀ, R=ΣGᵀG per layer and preconditions with L^{-1/4} G R^{-1/4}, an AdaGrad-family second-order optimizer. This implementation has rich performance devices: blocking, amortized update frequency, grafting, many distributors (DDP ZeRO-1, FSDP1/2, HSDP1/2, lossless versions), cost-model-based greedy load balancing, eigendecomposition warm start and convergence checks, and low-precision communication. Eigenvalue correction (SOAP), Muon (spectral descent) and Schedule-Free are also on the same framework.

## Speed claims
| Claim | Condition | Source |
|---|---|---|
| 28% faster training than the AlgoPerf baseline | Winner of the external tuning track | distributed_shampoo/README.md |

## Techniques
### 1. Blocking + merging small dimensions (blocked-preconditioner-max-dim)
Dimensions larger than max_preconditioner_dim (default 8192) are split, and small adjacent dimensions are merged when their product is below the threshold. 1024~8192 is the performance optimum (README); too small means kernel latency, too large means O(n³).

### 2. Amortized update frequency (amortized-preconditioner-refresh)
With precondition_frequency, the inverse root and eigendecomposition run every N steps. Before that (start_preconditioning_step), training uses the grafting method (Adam/SGD).

### 3. LPT greedy load balancing (lpt-greedy-block-assignment)
```python
for index, block_cost in sorted(enumerate(param_block_costs), key=itemgetter(1), reverse=True):
    min_load, gi = heapq.heappop(allocated_load_sizes)
    heapq.heappush(allocated_load_sizes, (min_load + block_cost, gi))
```
Cost model: AlignedMemoryCostModel (64B-aligned bytes) by default, and PolynomialComputationalCostModel (sum of polyval per dimension) approximates the inverse-root cost.

### 4. Flat communication buffer + low-precision communication (flat-comm-buffer-views, low-precision-communication)
Per-rank blocks are made views of one buffer, with a single all_gather_into_tensor. communication_dtype=fp16 + communicate_params=False recommended.

### 5. Eigendecomposition warm start and regularization (warm-started-eigenbasis-power-iteration, eigenvalue-shift-regularization)
- The QR algorithm starts from the previous Q, and is skipped if ‖B−diag(B)‖_F ≤ tol·‖B‖_F.
- If eigh fails, retry in fp64; an offload device can be selected.
- Negative/zero eigenvalues are shifted by −min(λ_min,0) and then ε, so that ε is not buried by large eigenvalues.

### 6. Avoiding host synchronization (no-host-sync)
Takes epsilon as a 0-d tensor to avoid `float(epsilon)` synchronization.

## Verification and measurement
tests/ unit tests, a GPU test workflow, examples CI (CIFAR-10). External validation with AlgoPerf.

## Anti-patterns
- CUDA 11.6~12.1 eigh low-rank instability.
- Even just comparing a tensor epsilon with a Python 0 creates synchronization (code comment).

## Sources
- https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/README.md
- https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/utils/shampoo_utils.py
- https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/utils/load_balancing_utils.py
- https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/preconditioner/matrix_functions.py
- https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/distributor/shampoo_ddp_distributor.py
