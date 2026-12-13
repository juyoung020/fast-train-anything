# KellerJordan/modded-nanogpt — NanoGPT speedrun

## Overview
A competition to reach FineWeb validation loss 3.28 fastest on 8xH100. Each record leaves `records/track_1_short/<date>_<name>/README.md` and a log, and the current code is `train_gpt.py` + the `track_1_short/` package. Each `perf/` module has a docstring with "what it replaces / why it is faster / invariants / source", so the rationale for every optimization is preserved.

## Speed claims
| Claim | Source |
|---|---|
| Under 40 s on 8xH100 (llm.c reproduction 45 min) | README.md |
| Under 330M tokens (llm.c 10B) | README.md |
| Separate transpose pass +10.7 s/run | perf/kernels/mlp.py |
| Full CUDA Graph saves ≈3.0 s/run | perf/cuda_graphs/step_graphs.py |

## Techniques
### 1. Muon → ANVIL (`optim/anvil.py`)
Momentum of matrix parameters is orthogonalized with a quintic polynomial (6 steps with re-derived Polar Express coefficients). Embeddings, head and scalars use Adam. Matrices of the same shape are grouped into a "bank" with bmm batching + per-rank slices.

### 2. Symmetric Gram kernel (`perf/kernels/polar_express.py`)
`A=XXᵀ` and `B=bA+cA²` are symmetric, so only tiles above the diagonal are computed and the register tile is stored on the opposite side with `output.T`, halving the GEMM work. `tl.swizzle2d(GROUP_SIZE_M=8)` group tile order reuses L2. Tiles are hard-coded from H100 autotuning (K=768: 128×128×64, 4 stages, 8 warps).

### 3. All-GEMM FP8 MLP (`perf/kernels/mlp.py`)
- Scales: input static 2^-4 (after RMSNorm max|x| ≤ √768 < 448·2^-4), gradient static 2^-6 (e5m2), activations post/dpre record this step's amax with the epilogue `tl.atomic_max` → scale for the next step (delayed scaling); weights have a one-step-late scale, so 12% headroom.
- The epilogue directly writes the FP8 operand for the next GEMM in both row-major and transposed layouts (a register tl.trans, so only the write cost).
- relu(pre) is not stored and is recovered by sqrt from e4m3 post.
- Pitfall: e4m3fn overflow = NaN → clamp before the cast; fast accum is turned off for gradient GEMMs.

### 4. FP8 lm_head + fused CE (`perf/kernels/cross_entropy.py`)
e4m3 logits → one NVRTC CUDA kernel does softcap (A·σ((z+B)/C)), MTP-weighted loss and e5m2 logit gradients in one pass. The softcap upper bound A is used as a fixed maximum, so the online max is skipped. The σ cache is fp16 (in bf16, 1-σ→0).

### 5. Full CUDA Graph + address survey (`perf/cuda_graphs/`)
Forward/backward graphs per StepGraphKey (shape and specialization values), an optimizer bank graph, and an FP8 weight update graph. Capture on the first visit, eager loss comparison on the second visit, and an uncaptured path after seal is fatal. A `data_ptr` survey before and after reset blocks rebinding.

### 6. Pinned memory ring (`perf/pinned_batches.py`)
A pageable `non_blocking` blocks the host through driver staging → a 16-slot pinned ring with a per-slot event.

### 7. Explicit communication schedule (`optim/anvil.py`, `perf/deferred_gathers.py`)
Hand-written order of reduce_scatter/update/all_gather, with the exchange of sparse rows (n-gram table, value embed) inserted in between. Embeddings and head accumulate gradients over 2 steps.

### 8. Other training recipes
Schedules for batch, sequence length and window size, document-boundary (BOS) alignment, tail EMA, sampled softmax, hashed bigram embedding sharding, etc. (README list).

## Verification and measurement
- Graph self-check (eager loss comparison).
- Statistical significance of the target loss with multiple seeds `statistics.md` per record.
- Compilation and warmup are outside the timing.

## Anti-patterns
- inductor coordinate_descent_tuning: forbidden because compilation takes 30 minutes.
- Standalone transpose kernel +10.7 s.

## Use in training
For RL and small-model training: (1) whole-step graph capture + pinned ring input, (2) Muon-type optimizers for sample efficiency, (3) fused loss on a large output layer, (4) documenting "replacement, reason, invariant" for each optimization.

## Sources
- https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/README.md
- https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/train_gpt.py
- https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/optim/anvil.py
- https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/kernels/polar_express.py
- https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/kernels/mlp.py
- https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/kernels/cross_entropy.py
- https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/cuda_graphs/step_graphs.py
- https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/cuda_graphs/baked_addresses.py
- https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/pinned_batches.py
