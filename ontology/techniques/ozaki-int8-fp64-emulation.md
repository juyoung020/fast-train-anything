# Ozaki-I: align FP64 matrix row/column exponents, split into INT8 slices, multiply on INT8 tensor cores, reconstruct FP64 with error-free transforms (`ozaki-int8-fp64-emulation`)

- Category: `precision`
- Bottleneck: `fp64-throughput`
- Repositories: 1

Also known as: Ozaki-I - sort FP64 matrix by row/column exponents, split into INT8 slices, multiply on INT8 tensor cores, and reconstruct FP64 with an error-free conversion

## Cases

### [NVIDIA/accelerated-computing-hub](../../analyses/NVIDIA__accelerated-computing-hub.md)

- Evidence: [tutorials/floating-point-emulation/notebooks/03-Ozaki-I-Emulation/03.01-UnfusedEmulation.ipynb · Slicing / Slice Multiplication / Error-free transformation](https://github.com/NVIDIA/accelerated-computing-hub/blob/bb3d1dbc6bda28922afe3a4dfe56b75b23df7857/tutorials/floating-point-emulation/notebooks/03-Ozaki-I-Emulation/03.01-UnfusedEmulation.ipynb), [tutorials/floating-point-emulation/notebooks/03-Ozaki-I-Emulation/03.03-FusedEmulation.ipynb · fully fused version](https://github.com/NVIDIA/accelerated-computing-hub/blob/bb3d1dbc6bda28922afe3a4dfe56b75b23df7857/tutorials/floating-point-emulation/notebooks/03-Ozaki-I-Emulation/03.03-FusedEmulation.ipynb)
- Use in training: Use INT8 tensor cores for simulation linear algebra (stiffness matrices, etc.) needing FP64 accuracy on consumer GPUs with weak FP64
- Pitfalls: Optimizations that skip some sub-slice products affect accuracy - cuBLAS decides the needed slice count automatically with ADP (arXiv 2511.13778)
- Pitfalls: Slicing is done with bit operations rather than FP64 arithmetic
- Pitfalls: HBM round-trips are removed in order: unfused (IGEMM+epilogue) -> partially fused -> fully fused (cuBLASDx)

