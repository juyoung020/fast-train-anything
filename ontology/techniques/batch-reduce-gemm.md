# BRGeMM: sum many small A_i·B_i products given by address arrays into the same C accumulator in one kernel (C += Σ A_i B_i) (`batch-reduce-gemm`)

- Category: `kernel-structure`
- Bottleneck: `launch-overhead`, `memory-roundtrip`
- Repositories: 2

Also known as: BRGEMM TPP — many A_i*B_i products into one C accumulator (address/offset/stride batch variants) / BRGeMM - sum several small A_i·B_i products given by address arrays into the same C accumulator inside one kernel (C += sum A_i B_i), expressing convolution, RNN and attention with this one

## Cases

### [libxsmm/libxsmm](../../analyses/libxsmm__libxsmm.md)

- Evidence: [documentation/libxsmm_mm.md · batch-reduce](https://github.com/libxsmm/libxsmm/blob/55c1e2da67b047420091eadf7b56898a861933ef/documentation/libxsmm_mm.md)
- Use in training: Build convolution/attention blocks from TPPs (LIBXSMM-DNN, TPP PyTorch extension)

### [uxlfoundation/oneDNN](../../analyses/uxlfoundation__oneDNN.md)

- Evidence: [doc/ukernel_api/operations/brgemm.md · Batch-Reduce General Matrix Multiplication](https://github.com/uxlfoundation/oneDNN/blob/524046ff905374b6403985c0b0d868b08f07587d/doc/ukernel_api/operations/brgemm.md), [src/cpu/x64/brgemm/brgemm.cpp · brgemm_kernel_execute](https://github.com/uxlfoundation/oneDNN/blob/524046ff905374b6403985c0b0d868b08f07587d/src/cpu/x64/brgemm/brgemm.cpp)
- Use in training: For a "sum of several products" such as gradient accumulation and convolution, sum in registers without writing the intermediate C to memory

```
The batch-reduce General Matrix Multiplication ukernel (BRGeMM) is an operation
that computes a small matrix multiplication batch and accumulates their results
```

