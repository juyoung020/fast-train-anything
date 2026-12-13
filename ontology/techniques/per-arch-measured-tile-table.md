# Per-GPU-generation (Ampere, Blackwell, RDNA, CDNA, Pascal) table of thread, occupancy, tile, and stream-k settings by quantization format × column count (`per-arch-measured-tile-table`)

- Category: `autotuning`
- Bottleneck: `cache-miss`, `low-occupancy`, `register-pressure`
- Repositories: 3

Also known as: A table of measured block sizes and warp counts per GPU generation (compute capability) / GEMM tile (bm,bn,bk,wm,wn) tables per device class (g/p small, d large), transpose form, dtype and problem size / Per-GPU-generation (Ampere, Blackwell, RDNA, CDNA, Pascal) table of threads, occupancy, tiles and stream-k settings by quant format × column count

## Cases

### [ggml-org/llama.cpp](../../analyses/ggml-org__llama.cpp.md)

- Evidence: [ggml/src/ggml-cuda/mmq-config-ampere.cuh · CASE(GGML_TYPE_..., nthreads, occupancy, I, J, sram_layout, K_vram, stream_k, fallback)](https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cuda/mmq-config-ampere.cuh), [ggml/src/ggml-cuda/mmq.cuh · ggml_cuda_mmq_get_config](https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cuda/mmq.cuh)
- Use in training: Keep kernel configs in measured per-generation tables and select by compute capability at runtime
- Pitfalls: Table has hundreds of entries, so every new format or GPU needs measurement and additions

```
CASE(GGML_TYPE_Q2_0, 256, 1, 128,  64, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K, true, false);
```

### [ml-explore/mlx](../../analyses/ml-explore__mlx.md)

- Evidence: [mlx/backend/metal/matmul.cpp · GEMM_TPARAM_MACRO](https://github.com/ml-explore/mlx/blob/245dac1470d9179e0de202fb14455556cbe539b4/mlx/backend/metal/matmul.cpp)
- Use in training: Keep training GEMM tiles as measured tables per device and shape category and pick at run time
- Pitfalls: The table is hand-tuned - must be re-measured when a new device generation arrives

```
} else if (devc == 'd') { /* Large device */
  if ((size_t)batch_size_out * M * N >= 1ul << 20) { /* large matmul */
    if (out.dtype() != float32) {
      if (2 * std::max(M, N) > K) { bm = 64; bn = 64; bk = 16; wm = 1; wn = 2; }
      else if (!transpose_a && transpose_b) { bm = 64; bn = 32; bk = 32; wm = 2; wn = 2; }
```

### [unslothai/unsloth](../../analyses/unslothai__unsloth.md)

- Evidence: [unsloth/kernels/cross_entropy_loss.py · _CHUNKED_FORWARD_CONFIGS](https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/cross_entropy_loss.py), [unsloth/kernels/cross_entropy_loss.py · _chunked_evict_at](https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/cross_entropy_loss.py)
- Use in training: Pin per-generation measurement tables with lru_cache instead of runtime autotune to remove first-step tuning delay and nondeterminism
- Pitfalls: The evict_first cache hint helps T4 and A100 but hurts H100 and B200 - must be re-measured per generation

```
_CHUNKED_FORWARD_CONFIGS = {
    (7, 5): (16384, 8, None),
    (8, 0): (16384, 8, 163840),
    (10, 0): (8192, 4, None),
    (12, 0): (8192, 4, None),
}
# Read-once chunks: evict_first helps T4 / L4 / A100, hurts H100 and B200
```

