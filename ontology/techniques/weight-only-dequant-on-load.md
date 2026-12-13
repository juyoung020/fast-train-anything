# When hardware MMA lacks FP4, keep only weights 4-bit in DRAM and dequantize B fragments into registers right before use (`weight-only-dequant-on-load`)

- Category: `quantization`
- Bottleneck: `memory-bandwidth`, `memory-capacity`
- Repositories: 1

Also known as: If the hardware MMA cannot take FP4, keep only the weights at 4 bits in DRAM and unpack the B fragment to bf16 in registers (or per K-strip in shared memory) just before consumption to feed the existing dense MMA - a residency (memory) gain, not throughput

## Cases

### [modular/modular](../../analyses/modular__modular.md)

- Evidence: [max/kernels/src/linalg/matmul/gpu/apple/FP4_DESIGN.md · Approach - weight-only quantization / Correctness anchor](https://github.com/modular/modular/blob/f15175c6a84bc36b2b1946131084757be87c7980/max/kernels/src/linalg/matmul/gpu/apple/FP4_DESIGN.md), [max/kernels/src/linalg/matmul/gpu/apple/fp4_matmul.mojo · fp4 matmul kernel](https://github.com/modular/modular/blob/f15175c6a84bc36b2b1946131084757be87c7980/max/kernels/src/linalg/matmul/gpu/apple/fp4_matmul.mojo)
- Use in training: When fitting large policy and world models on memory-tight devices, keep only the weights low-bit and check correctness bit-for-bit against 'unpack and dense GEMM'
- Pitfalls: The dequantized fragment must be emitted in the same lane->element order as the dense path to be bit-identical - a new layout adds verification burden
- Pitfalls: The tensor-level scale is folded in as a float32 multiply after the matmul outside the kernel

```
The FP4 weight is dequantized to bfloat16 at the point it is consumed for the MMA — either in-register per
B-fragment ... or cooperatively into threadgroup memory once per K-strip
It is not a throughput win: dequant-on-load is slower per FLOP than a dense bf16 GEMM
the fused dequant-matmul is **bit-for-bit identical** to "materialize the weight to bfloat16, then run the dense GEMM."
```

