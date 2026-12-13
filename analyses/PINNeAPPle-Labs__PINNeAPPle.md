# PINNeAPPle-Labs/PINNeAPPle analysis

## Overview
A large PyTorch-based Physics AI toolkit (PINN, neural operators, geometry, solvers, data, UQ). The parts directly touching training speedup are `pinneapple_neural/trainer` (a collection of PINN training techniques), `pinneapple_core/native` (C ABI kernels), `benchmarks` (measurement method). relevance: core.

## Speed claims
| Claim | Condition | Source |
|---|---|---|
| heat_step_2d 15.7× (C vs NumPy, median of pairwise ratios) | 129², 50 steps, Apple arm64, range 1.4–99.3× | benchmarks/_out/native_backend.md |
| jacobi_2d 5.6× | 513², 200 iterations, range 4.0–8.2× | same |
| laplacian_2d 3.1× / 5.8× | 129² / 513², bit-identical | same |
| Burgers SSBroyden 543 s, loss 2.76e-6 vs BFGS 22622 s, 4.25e-5 | 5081 parameters, reduced budget | benchmarks/_out/ssqn_paper_benchmarks.json |

## Techniques
### Self-scaled quasi-Newton (self-scaled-quasi-newton)
- `self_scaled_qn.py`: follows the formulas of Urban et al. JCP 2025 exactly. Computed without an inverse matrix via `s·H⁻¹s = -α s·g`; if tau/phi is non-finite, only that step falls back to BFGS. strong-Wolfe reuses torch's built-in `_strong_wolfe`.
- Pitfalls: dense H (n²), so only for a few thousand parameters. In the same results file, rel_l2 shows no improvement.

### RAR adaptive collocation points (residual-adaptive-resampling)
- `AdaptiveCollocationSampler._resample`: `p = α r²/Σr² + (1-α)/N`, combines residual-based sampling with uniform sampling from the rest.

### Loss balancing (relative-loss-balancing)
- `loss_balancer.py`: ReLoBRaLo (no extra backpropagation), SoftAdapt, augmented Lagrangian, PCGrad, InverseDirichlet, LRAnnealing, AutoBalancer. `multiadam.py`: per-loss-term (m, v).
- Pitfalls: ReLoBRaLo per-loss `.item()` → synchronization.

### Causal weighting / time marching / repeated L-BFGS
- `causal.py` `w_k = exp(-ε Σ_{j<k} L_j)`; `time_marching.py` sequential training per window; `lbfgs_finetune.py` resampling every round. A comment cites a case where "600 large-batch L-BFGS iterations thrashed a history_size=50 buffer for days".

### C ABI native kernels (native-c-abi-kernels-numpy-reference)
- `pinneapple_core/native/csrc/kernels.c` + header `pinneapple_native.h` (`pp_abi_version`, `pp_ops`, `pp_call`). Built with `cc -O3 -fno-fast-math` and stored in the user cache under a hash path, ABI mismatches are rejected, and without a compiler it falls back to NumPy and shows the reason.

### Interleaved pairwise timing (interleaved-ab-measurement)
- `benchmarks/native_backend.py` `_pairs`: alternate the order and measure back to back, with the median and range of pairwise ratios. It records that block-wise measurement swung the speed ratio 4x on the same machine.

### Per-device AMP (amp-dtype-per-device)
- `trainer.py` `amp_settings`: cuda=fp16+GradScaler, cpu=bf16, mps=off.

## Verification and measurement
- Column of maximum absolute difference between native and NumPy, truncation error checked with manufactured solutions. 972 test files.

## Anti-patterns
- Lower loss ≠ lower error (SSQN result). Block-wise A/B measurement. Fixed-batch long L-BFGS.

## Sources
- https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_neural/trainer/self_scaled_qn.py
- https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_neural/trainer/collocation.py
- https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_neural/trainer/loss_balancer.py
- https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_neural/trainer/lbfgs_finetune.py
- https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_neural/trainer/trainer.py
- https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_core/native/csrc/kernels.c
- https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/benchmarks/native_backend.py
- https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/benchmarks/_out/native_backend.md
- https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/benchmarks/_out/ssqn_paper_benchmarks.json
