# NVIDIA-NeMo/Emerging-Optimizers

## Overview
A research library of "matrix preconditioning and orthogonalization" optimizers from the NVIDIA NeMo team. Muon family (Muon, AdaptiveMuon, PolarGrad, Scion, Spel, Aurora, MOP), Shampoo/SOAP (v3, KL-Shampoo), PSGD, Riemannian optimizers, scalar optimizers (Adam, Lion, AdEMAMix, LaProp, etc.). The performance highlights are the Triton SYRK kernel (TMA + warp specialization), TP-supported Newton-Schulz, low-cost updates of the SOAP eigenbasis, and a precision-pitfalls document (primer).

## Speed claims
No repository-level numeric claims (only benchmark scripts are provided).

## Techniques
### 1. SYRK kernel (symmetric-gram-half-compute, warp-specialized-producer-consumer)
```python
IS_ABOVE_DIAG = pid_m * TILE_M + TILE_M <= pid_n * TILE_N
if IS_ABOVE_DIAG: return
tl.assume(pid_m >= 0); tl.assume(pid_n >= 0)
for k in tl.range(num_tiles_k, warp_specialize=WARP_SPECIALIZE):
    x = a_desc.load([offs_row, offs_k]); y = a_t_desc.load([offs_col, offs_k])   # TMA
    acc = tl.dot(x, y.T, acc=acc)                                                # fp32 accumulation
if beta != 0.0: acc = beta * c_desc.load(...).to(tl.float32) + acc               # epilogue fusion
d_desc.store([offs_row, offs_col], d); d_t_desc.store([offs_col, offs_row], d.T)  # mirror
```
- Search space: TILE_M/N/K ∈ {64,128,256}, GROUP_SIZE_M ∈ {2,4,8}, warps {4,8}, stages {2,3,4}; invalid configurations are pruned in advance with prune_configs_by, and a separate kernel exists for small matrices.
- Automatic fallback when the TMA 16-byte alignment condition is not met.

### 2. Newton-Schulz utilities (polar-express-per-iteration-coefficients, tensor-parallel-newton-schulz)
- Coefficient sets: simple/quintic/polar_express/cans/aol/deepseekv4/custom; iteration modes cycle, repeat_last, repeat_penultimate.
- TP: duplicated (all_gather, then each computes everything and returns only its own piece) vs distributed (shard the short dimension + norm all_reduce).
- With precision="medium", it is explicitly converted to bf16 for NS.

### 3. SOAP v3 (warm-started-eigenbasis-power-iteration, matmul-precision-scoped, eigh-fp64-fallback)
- Seed with eigh at the first step, then `Q = qr(L @ Q).Q` once afterwards. Eigenvalues are taken as the diagonal only with `(QᵀL * Qᵀ).sum(-1)`.
- Kronecker factor accumulation in fp32 "high", eigenvalue extraction in "highest".
- primer: computing diag(QᵀLQ) in TF32 on a 7-digit spectrum destroys the tail eigenvalues, causing gradient spikes.

### 4. Layer-wise distributed optimizer (round-robin-param-compute-allgather)
primer document: element-wise ZeRO is unsuitable for Muon → per-layer ownership + variable all_gatherv. Megatron Core layer_wise_optimizer.py.

## Verification and measurement
- Comparison against reference implementations (tests/soap_reference.py, contrib/muown_reference.py), convergence tests (tests/convergence), L0/L1 CI, codecov.
- benchmarks/ has NS quality and speed, SYRK, and SOAP benchmarks.

## Anti-patterns
- If load_state_dict is called with bf16 parameters + fp32 optimizer state, the state is cast to bf16 and causes a dtype error at the next step (README Pitfalls).
- Eigenvalue computation with the TF32 default.

## Sources
- https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/triton_kernels/syrk.py
- https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/orthogonalized_optimizers/muon_utils.py
- https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/utils/eig.py
- https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/shampoo/soap_v3.py
- https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/docs/primer/gradient_spike/tf32-eigval-precision-loss.md
- https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/docs/primer/layerwise-distributed-optimizer.md
