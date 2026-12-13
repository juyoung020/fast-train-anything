# ArnauMiro/pyLowOrder

commit `613ffcfb78cf0661c4c8d73ae6b0d643d658a09c` · MIT · Python/Cython/C(MPI, LAPACK/MKL, FFTW), cupy · relevance: core

## Overview
pyLOM, BSC's massively parallel ROM library. POD, DMD, SPOD (parallel C kernels), NN surrogate models (VAE, GNS, PINN, KAN, SHRED, diffusion), and an RL environment for airfoil shape optimization. README: "All pyLOM modules are GPU-enabled", paper "Toward a GPU-enabled billionaire SVD".

## Speed claims
No figures in the repository (see the paper).

## Techniques
1. **TSQR tree reduction (tsqr-tree-reduction, new technique)**: `pyLOM/vmmath/src/qr.c` `dtsqr`: each rank does a local QR → R (n×n) is merged over `log2(next_power)` stages with MPI_Send/Recv → Q is updated by back-propagation. `svd.c` `dtsqr_svd`: SVD of the n×n R, then `Ui = Qi·Ur`. Communication volume is independent of the row count.
2. **Parallel randomized SVD (randomized-svd-subspace-iteration, new technique)**: `drandomized_svd(…, r, q, seed)`, POD `method='randomized'`, default q=3.
3. **Energy truncation (energy-truncation-rank, new technique)**: `POD.truncate`: for r<1 use a residual criterion, for r≥1 use a count.
4. **GPU selection and warmup (gpu-context-warmup, new technique)**: `utils/gpu.py` `gpu_device(rank%gpu_per_node)`, `gpu_warmup` small matmul/QR/SVD.
5. **Instrumentation (layered-profiling)**: `@nvtxp` NVTX ranges, `@cr` channel timers (call count, min, max, sum) reduced with MPI.

## Use in training
Dimensionality reduction of large snapshot/rollout matrices across multiple nodes, input compression for surrogate models, warmup before GPU measurement, and per-function instrumentation.

## Sources
- https://github.com/ArnauMiro/pyLowOrder/blob/613ffcfb78cf0661c4c8d73ae6b0d643d658a09c/pyLOM/vmmath/src/qr.c
- https://github.com/ArnauMiro/pyLowOrder/blob/613ffcfb78cf0661c4c8d73ae6b0d643d658a09c/pyLOM/vmmath/src/svd.c
- https://github.com/ArnauMiro/pyLowOrder/blob/613ffcfb78cf0661c4c8d73ae6b0d643d658a09c/pyLOM/POD/wrapper.py
- https://github.com/ArnauMiro/pyLowOrder/blob/613ffcfb78cf0661c4c8d73ae6b0d643d658a09c/pyLOM/utils/gpu.py
- https://github.com/ArnauMiro/pyLowOrder/blob/613ffcfb78cf0661c4c8d73ae6b0d643d658a09c/pyLOM/utils/cr.py
