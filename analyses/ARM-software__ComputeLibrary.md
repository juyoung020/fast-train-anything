# ARM-software/ComputeLibrary

## Overview
Arm's official CV/ML library. The key part is that arm_gemm picks among candidate kernels with a cost model.

## Techniques
### Cost-model kernel selection (`cost-model-kernel-selection`)
`gemm_interleaved.hpp` `estimate_cycles`:
```cpp
float mac_cycles     = total_macs / params.kernel_macs_cycle;
float prepare_cycles = prepare_bytes / params.prepare_bytes_cycle;
float merge_cycles   = merge_bytes / params.merge_bytes_cycle;
if (parallelism_available < args._maxthreads) total_cycles *= maxthreads / parallelism_available;
```
Picks the minimum cost among the candidates in `gemm_fp32.cpp` (support check, cost, generating lambda). A kernel that has only axes that cannot be split in parallel gets a penalty proportional to the thread count.

### Per-core performance table (`microarch-tuned-kernel-variants`)
`a64_hybrid_fp32_mla_6x16.hpp`: A53 1.43, A55r1 2.986, A73 2.56, A510 3.88, V1 13.43 MAC/cycle. A dedicated A55 version exists.

### Cache-based blocking (`cache-size-tile-selection`): k block = L1/2, x block = L2×0.9.
### bf16 MMLA fast_mode (`matrix-extension-outer-product`): changes results, accuracy must be checked.
### Indirect convolution (`indirection-buffer-conv`): `gemm_hybrid_indirect.hpp`.

## Use in training
A pattern that picks a path immediately from a hardware throughput table plus a simple cost formula, before any measured autotuning.

## Sources
- https://github.com/ARM-software/ComputeLibrary/blob/aa3b40f2d77f9c2cc3a395ecd958ce726be906d4/src/core/NEON/kernels/arm_gemm/gemm_interleaved.hpp
- https://github.com/ARM-software/ComputeLibrary/blob/aa3b40f2d77f9c2cc3a395ecd958ce726be906d4/src/core/NEON/kernels/arm_gemm/gemm_fp32.cpp
- https://github.com/ARM-software/ComputeLibrary/blob/aa3b40f2d77f9c2cc3a395ecd958ce726be906d4/src/core/NEON/kernels/arm_gemm/kernels/a64_hybrid_fp32_mla_6x16.hpp
