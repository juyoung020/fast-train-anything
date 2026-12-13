# GPTQ in-block column loop as one CUDA kernel (`fused-gptq-block-kernel`)

- Category: `kernel-fusion`
- Bottleneck: `launch-overhead`, `memory-roundtrip`, `python-overhead`
- Repositories: 1

Also known as: GPTQ inner-block column loop as a single CUDA kernel - 1 CTA = 1 output row, 1 lane = 1 column held in registers, the pivot lane broadcasts the error via shared memory and the remaining columns update

## Cases

### [ModelCloud/GPTQModel](../../analyses/ModelCloud__GPTQModel.md)

- Evidence: [gptqmodel_ext/gptq_block/gptq_block.cu · block_update_kernel](https://github.com/ModelCloud/GPTQModel/blob/1165802e35751d3914929233385057207e74079a/gptqmodel_ext/gptq_block/gptq_block.cu)
- Use in training: A sequential update loop that launches hundreds of small tensor ops per column becomes one row-parallel, column-serial kernel
- Pitfalls: Rounding pinned with __fdiv_rn/__fmul_rn/__fsub_rn to be bit-identical to eager, host built with --fmad=false, NaN preserved like torch.clamp
- Pitfalls: Block width (kWidth) equals thread count - 2 __syncthreads per block x number of columns

```
// One CTA owns one output row. Each lane keeps one column in a register;
// the pivot lane publishes the error before the remaining columns update.
if (col == pivot) { ... pivot_error = __fdiv_rn(residual, diagonal); }
__syncthreads();
if (col >= pivot) value = __fsub_rn(value, __fmul_rn(pivot_error, h));
__syncthreads();
```

