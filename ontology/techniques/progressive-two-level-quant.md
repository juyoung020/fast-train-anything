# Two-level quantization: weights to INT8 with per-channel FP scales, then to UINT4 with per-group INT8 scales and zero-points (`progressive-two-level-quant`)

- Category: `quantization`
- Bottleneck: `compute-bound`, `instruction-throughput`
- Repositories: 1

Also known as: Two-stage quantization - first quantize weights to INT8 with per-channel FP scales, then to UINT4 with per-group INT8 scales and zero points - at run time only restore 4-bit to INT8, GEMM on INT8 tensor cores, floating-point scales once in the epilogue

## Cases

### [mit-han-lab/omniserve](../../analyses/mit-han-lab__omniserve.md)

- Evidence: [kernels/csrc/qgemm/w4a8_per_group/gemm_cuda.cu · share_to_reg_one_stage_B / mma_m16n8k32](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/qgemm/w4a8_per_group/gemm_cuda.cu)
- Effect: claim: Throughput 1.2-3.5x vs TensorRT-LLM; source: README.md; conditions: A100 and L40S
- Use in training: To feed low-bit weights straight into integer tensor cores, design the quantization so the restored result stays within the INT8 range
- Pitfalls: The stage-1 range must be set conservatively so the stage-2 group scales do not exceed the INT8 range (inferred - overflow prevention)
- Pitfalls: README - the per-channel build is recommended for A100 and the per-group build for L40S - the best build differs by GPU

```
"mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32"
dense_kernel0(..., in_feats, kernel, zeros, scales_i8, wscales, ascales, out_feats, ...)
```

