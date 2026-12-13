# Reference document: CUDA C++ Best Practices Guide (NVIDIA)

Source: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/

## Key points (with the document's priority labels kept as is)
- High
  - First find hotspots with a profile (APOD: Assess → Parallelize → Optimize → Deploy).
  - Minimize host↔device transfers. Keep intermediate data on the device. Run small kernels on the GPU even if slower than the CPU when it avoids a transfer.
  - Coalesce global memory. A warp's accesses are grouped into 32-byte transactions.
  - Effective bandwidth = (bytes read + bytes written) / 1e9 / time.
  - Avoid divergence within a warp.
- Shared memory: 32 banks × 4 B. Different addresses in the same bank are serialized, and the same address is broadcast. The fix is padding (+1 column).
- Pinned memory transfers fast, but overuse degrades system performance. Overlap needs cudaMemcpyAsync + a non-default stream.
- Medium
  - Threads per block a multiple of 32, at least 64, starting point 128~256. Number of blocks > number of SMs.
  - Limit registers with `__launch_bounds__` / `-maxrregcount` and check with `--ptxas-options=-v`.
  - Fast math: `__expf`, `__sinf`, `__fdividef`, `rsqrtf`, `sinpi`, `exp2`. `-use_fast_math` flushes denormals to zero.
- Low: literals as `1.0f`, division by powers of two as shifts and masks, loop counters as signed integers (room for optimization).

## Linked techniques
- coalesced-thread-mapping, effective-bandwidth-metric, measure-warmup-batch-sync → leimao__CUDA-GEMM-Optimization.yaml
- pinned-host-staging, compute-io-overlap-async → NVIDIA__accelerated-computing-hub.yaml
