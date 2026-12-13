# microsoft/dion

## Overview
A practical implementation of orthogonalizing optimizers for distributed training (Muon, NorMuon, Dion, Dion2, Dion3). Based on PyTorch 2.7+ DTensor (FSDP2, TP). Three core axes: (1) gather sharded matrices with all-to-all and orthogonalize a whole batch of matrices per rank (mega-batch), (2) accelerate the orthogonalization itself with a Triton symmetric-GEMM kernel, Polar Express coefficients and AOL pre-scaling, (3) the Dion family reduces the matrix first (low rank / top-α rows), orthogonalizes it, and compensates the loss with error feedback. Also includes a CUDA Graph wrapper for the optimizer step.

## Speed claims
| Claim | Condition | Source |
|---|---|---|
| rank_fraction=0.25 is almost equivalent to full rank at 3B | quality claim | README.md |
| Graph capture turns tens of ms of host dispatch into 1 launch | sharded step, several-B scale | dion/cuda_graph.py docstring |

## Techniques
### 1. Triton kernel computing half of the symmetric Gram (symmetric-gram-half-compute)
```python
skip_block_above_diag = (LOWER_UPPER != 0) and (m_idx + BLOCK_SIZE_M <= n_idx)
if skip_block_below_diag or skip_block_above_diag: return
a_ptrs  = A_ptr + (offs_m[:, None]*a_stride_r + offs_k[None, :]*a_stride_c)
at_ptrs = A_ptr + (offs_k[:, None]*a_stride_c + offs_n[None, :]*a_stride_r)  # transpose = swap strides
for k in tl.range(0, tl.cdiv(K, BLOCK_SIZE_K)):
    accumulator = tl.dot(a, at, accumulator, input_precision=INPUT_PRECISION)  # fp32 accumulation
tl.store(c_ptrs, output, mask=c_mask); tl.store(c_ptrs_t, output.T, mask=c_mask_t)
```
- Tiles: BM∈{64,128}, BN∈{64,128,256}, BK∈{64,128}, (stages,warps)∈{(3,4),(3,8),(4,4)}, autotuned with the BM/BN ratio limited to ≤2. GROUP_SIZE_M=8 swizzle2d for L2 reuse.
- ns_line_2 fuses C = α·A·Aᵀ + β·A in the epilogue (since A is symmetric, A@A = A@Aᵀ). ns_line_3 fuses C = a·X + B@X.
- Buffers A, B, C are preallocated and only references are swapped with `X, C = C, X`, so there is no allocation or copy per iteration.
- Pitfall: with fp32 input the reduction tree inside Triton has a larger error than cuBLAS, so the test allows a 5x margin.

### 2. Polar Express coefficients / AOL pre-scaling (polar-express-per-iteration-coefficients, gram-prescale-skip-iteration)
- A different (a,b,c) for each iteration. Safety factor 1.02 in the norm normalization.
- For tall matrices, instead of transposing, multiply XᵀX and multiply on the right.
- fast version: rsqrt scale from the row absolute sums of the first Gram → rescale the Gram with s_i s_j and reuse it → 4 iterations.

### 3. Mega-batch all-to-all orthogonalization (all-to-all-megabatch-unshard) + generator-based asynchrony (generator-async-comm-overlap)
- N matrices of the same shape are padded to a multiple of world_size → stack+unflatten → all_to_all (async) → yield → NS on all matrices → all_to_all again.
- AsyncRuntime runs several AsyncTasks (generators) up to max_concurrent_tasks, computing another batch while one batch waits on communication.

### 4. CUDA Graph optimizer wrapper (cuda-graph-capture, device-tensor-hyperparams)
- Capture inner.step() after warmup_steps, with one replay immediately after capture (otherwise one step is missed).
- group["lr"] itself is a device tensor: the torch scheduler updates it in place outside the graph.
- The AdamW step counter also goes `_foreach_add_` then `_fused_adamw_` on the device.
- Many pitfalls (scalars other than lr get baked in, set_to_none=False, parameters with grad None are permanently excluded, NCCL graph release()).

### 5. Dion2 submatrix selection + error feedback (submatrix-selection-error-feedback), Dion low-rank DP synchronization (low-rank-compressed-dp-sync)
- Only k=ceil(α·n) rows are orthogonalized and communicated by row-norm topk (sorted=False). With k fixed, it is graph friendly.
- Dion: like PowerSGD, only the low-rank factors are all-reduced → momentum decoupled, synchronization needed before checkpoints.

## Verification and measurement
- tests/test_newton_shulz.py: error comparison against a numpy float64 reference, int64 offset regression probe.
- tests/test_cuda_graph.py: bitwise match between eager and replay.
- benchmark/benchmark_newton_shultz.py: TFLOPS with FLOP=4m²n+2m³.

## Anti-patterns
- int32 pointer-offset product overflow (large batches): after fixing it, the old bug was kept as a probe to verify the checker.
- A float hyperparameter scheduled inside a graph is silently frozen: the wrapper blocks late opt-in with an exception.

## Sources
- https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/newton_schulz_triton.py
- https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/polar_express.py
- https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/megabatch_base.py
- https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/opt_utils.py
- https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/cuda_graph.py
- https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/scalar_opts.py
- https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/dion2.py
- https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/README.md
