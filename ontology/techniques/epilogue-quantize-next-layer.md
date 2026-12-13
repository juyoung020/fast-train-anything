# Quantize GEMM epilogue output to 4 bits directly (after smoothing-factor multiply) via warp-level max reduction and scale computation, writing the next layer's input format (`epilogue-quantize-next-layer`)

- Category: `kernel-fusion`
- Bottleneck: `memory-roundtrip`, `postprocessing-cost`
- Repositories: 1

Also known as: In the GEMM epilogue, quantize the output directly to 4 bits (after multiplying the smoothing factor) by warp-level max reduction and scale computation, writing it in the next layer's input format

## Cases

### [nunchux-ai/nunchaku](../../analyses/nunchux-ai__nunchaku.md)

- Evidence: [src/kernels/zgemm/gemm_w4a4.cuh · EpilogueQuantize / quantize_w4a4_fp4_from_fpsum_warp](https://github.com/nunchux-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/src/kernels/zgemm/gemm_w4a4.cuh)
- Use in training: In low-precision chained layers, remove the round trip of writing a high-precision output to memory and reading it back to quantize
- Pitfalls: Lanes with the same group in the MMA fragment layout must be shuffle-reduced, so the lane mapping follows the PTX fragment convention

```
// lane 0,1,2,3 / 4,5,6,7 / ...  should have identical maxvalue now
qpacks[j][i] = quantize_float2_fp4(fval) << (laneId % 4 * 8);
half2_t ws1 = broadcast_wscale(smooth, (group * NUM_PACKS + j) * 4, laneId);
```

