# modular/modular — Mojo / MAX kernels

Commit `f15175c6a84bc36b2b1946131084757be87c7980`. Only part of `max/kernels/src/linalg/matmul`.

## Techniques
1. **comptime-unrolled NEON microkernel** (`register-blocked-microkernel`): `cpu/neon.mojo::_accumulate_lane`: load the A row vector → per-lane FMA, simd loads of the packed B buffer.
2. **Compile-time layout assert** (`compile-time-dims`).
3. **Multistage cp.async + ldmatrix swizzle** (`multistage-async-copy-pipeline`): `_multistage_gemm_gpu.mojo::multistage_mma`.
4. **Accumulator as the next MMA input** (`accumulator-as-next-mma-operand`): `_pack_c_frags_as_a_frags`: 16x8 fp32 fragment → 16x16 half A fragment.
5. **Weight-only FP4, dequantized at consumption** (`weight-only-dequant-on-load`): `apple/FP4_DESIGN.md`: the M5 MMA does not support FP4 → W4A16, unpacked in registers or in K-strip shared memory. Throughput loss, resident-memory gain. Bit-identical to the dense path (`reference-parity-test`).

## Use in training
A 2-layer MLP policy in one kernel: the first GEMM accumulator goes from registers to the second GEMM input. Optimization verification aims at bit-identity with the existing path.

## Sources
- https://github.com/modular/modular/blob/f15175c6a84bc36b2b1946131084757be87c7980/max/kernels/src/linalg/matmul/cpu/neon.mojo
- https://github.com/modular/modular/blob/f15175c6a84bc36b2b1946131084757be87c7980/max/kernels/src/linalg/matmul/gpu/_multistage_gemm_gpu.mojo
- https://github.com/modular/modular/blob/f15175c6a84bc36b2b1946131084757be87c7980/max/kernels/src/linalg/matmul/gpu/apple/FP4_DESIGN.md
