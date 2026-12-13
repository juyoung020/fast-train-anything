# For symmetric outputs like X·Xᵀ compute only upper tiles and fill the lower triangle by transposed register-tile stores (half the GEMM work) (`symmetric-gram-half-compute`)

- Category: `tensor-cores`
- Bottleneck: `compute-bound`
- Repositories: 3

Also known as: Compute only one-side tiles of the diagonal for symmetric results like X·Xᵀ and store the mirror by transposing / For symmetric outputs like X·Xᵀ compute only tiles above the diagonal and fill the lower triangle by storing register tiles transposed (half the GEMM work) / SYRK (A·Aᵀ) kernel - tiles above the diagonal return immediately, the result of the lower tile is transposed and stored above too

## Cases

### [KellerJordan/modded-nanogpt](../../analyses/KellerJordan__modded-nanogpt.md)

- Evidence: [track_1_short/perf/kernels/polar_express.py · XXT_kernel / XTX_kernel / ba_plus_cAA](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/kernels/polar_express.py)
- Use in training: When symmetric products are the hot path (Gram matrices, covariance, Shampoo/SOAP preconditioners), compute only half.
- Pitfalls: tile configs hardcode H100 autotune results per K (K=768 → 128x128x64, stages 4, warps 8).

```
skip_block_below_diag = (LOWER_UPPER == 0) and (n_idx + BLOCK_SIZE_N <= m_idx)
if skip_block_below_diag or skip_block_above_diag: return
...
accumulator = tl.dot(a, at, accumulator)
tl.store(c_ptrs, output, mask=c_mask)
tl.store(c_ptrs_t, output.T, mask=c_mask_t)   # mirrored
```

### [NVIDIA-NeMo/Emerging-Optimizers](../../analyses/NVIDIA-NeMo__Emerging-Optimizers.md)

- Evidence: [emerging_optimizers/triton_kernels/syrk.py · syrk_kernel_bf16](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/triton_kernels/syrk.py)
- Use in training: Saves half the GEMM when accumulating Newton-Schulz and Shampoo Kronecker factors (GGᵀ).
- Pitfalls: TMA needs 16-byte alignment - if rows/cols are not multiples of 8 (bf16), skip SYRK and use a regular GEMM (log [SYRK-SKIP])
- Pitfalls: If beta≠0, C must also be symmetric (assumption)
- Pitfalls: In absl test mode, autotune configs are cut to one to shorten test time

```
IS_ABOVE_DIAG = pid_m * TILE_M + TILE_M <= pid_n * TILE_N
if IS_ABOVE_DIAG: return
for k in tl.range(num_tiles_k, warp_specialize=WARP_SPECIALIZE):
    x = a_desc.load([offs_row, offs_k]); y = a_t_desc.load([offs_col, offs_k])
    acc = tl.dot(x, y.T, acc=acc)
d_desc.store([offs_row, offs_col], d)
if not SKIP_UPPER_TRIANGLE: d_t_desc.store([offs_col, offs_row], d.T)
```

### [microsoft/dion](../../analyses/microsoft__dion.md)

- Evidence: [dion/newton_schulz_triton.py · ns_line_1_kernel](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/newton_schulz_triton.py), [dion/newton_schulz_triton.py · ns_line_2_kernel](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/newton_schulz_triton.py)
- Use in training: Roughly halves the FLOPs of Newton-Schulz, Gram-matrix and covariance (XXᵀ) computation. Effective for large models where the optimizer step is the bottleneck.
- Pitfalls: Reads Aᵀ through the same pointer with swapped strides (at_ptrs) instead of materializing it - no transpose copy
- Pitfalls: Batch offsets must be multiplied in int64 (_batch_offset). An int32 product overflows at large batches - pinned by a test
- Pitfalls: fp32 inputs use ieee, bf16 uses tf32 input_precision. ROCm only ieee
- Pitfalls: First run autotunes (BM 64/128 x BN 64/128/256 x BK 64/128 x stages/warps), taking several minutes

```
skip_block_above_diag = (LOWER_UPPER != 0) and (m_idx + BLOCK_SIZE_M <= n_idx)
if skip_block_below_diag or skip_block_above_diag: return
for k in tl.range(0, tl.cdiv(K, BLOCK_SIZE_K)):
    a = tl.load(a_ptrs, mask=...); at = tl.load(at_ptrs, mask=...)
    accumulator = tl.dot(a, at, accumulator, input_precision=INPUT_PRECISION)
tl.store(c_ptrs, output, mask=c_mask)
tl.store(c_ptrs_t, output.T, mask=c_mask_t)   # mirror
```

