# ARM-software/kleidiai

## Overview
Arm's official AI microkernels (one .c/.h pair each, no dependencies, stateless). Used by llama.cpp, XNNPACK and PyTorch. The main workload is int4 weights × dynamic int8 activation GEMM.

## Techniques
### int4 nibble unpacking (`int4-nibble-shift-unpack`)
`kai_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod.c`:
```asm
movi v5.16b, #0xf0
shl  v24.16b, v0.16b, #0x4      // low nibble → upper 4 bits (value×16, sign kept)
and  v0.16b, v0.16b, v5.16b     // upper nibble as is (value×16)
sdot v4.4s, v24.16b, v28.16b
```
sdot is applied directly to the ×16 int8 without sign extension (sshr), and the 1/16 is absorbed into the float scale: one instruction per nibble.

### dot/matrix instructions (`int8-dot-instructions`, `matrix-extension-outer-product`)
Variant name = `qai8dxp{mr}x{kr}_qsi4cxp{nr}x{kr}_{tile}_{ISA}` (neon_dotprod, sve_i8mm, sme2_mopa/sdot). kai_mr/nr/kr/sr constants.

### Fused quantization+packing (`quantize-during-pack`), weight pre-packing (`offline-weight-repack`)
The LHS does per-row dynamic quantization in the same pass as packing. The RHS appends column sums, scales and biases so the zero-point correction happens inside the kernel.

### Stateless tile API (`stateless-tile-ukernel-api`)
Processes only part of the output, so it sits on the caller's thread pool (no internal pool in the library = no oversubscription).

## Pitfalls
An SME kernel cannot be used inside a call chain that already uses ZA. kr/sr pair with the packing format.

## Sources
- https://github.com/ARM-software/kleidiai/blob/22b017192033ee1d2189935b01c678fa3d7faa4d/kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4cxp/kai_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod.c
- https://github.com/ARM-software/kleidiai/blob/22b017192033ee1d2189935b01c678fa3d7faa4d/README.md
