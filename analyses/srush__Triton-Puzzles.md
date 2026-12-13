# srush/Triton-Puzzles — 12 Triton puzzles (no GPU, via the interpreter)

## Overview
The Triton version of GPU-Puzzles. The order is constant add → outer product → fused outer product → fused backward → Long Sum → Long Softmax → Simple FlashAttention → 2D Conv → Matmul → quantized Matmul. Run on the CPU with Triton's interpreter mode (Triton-Viz), which shows block load/store masks and pointer arithmetic as pictures.

## Speed claims
None.

## Techniques
### 1. Block online softmax / FlashAttention (online-softmax-flash-tiling)
The Long Softmax puzzle splits a row into blocks and updates max and sum with a single read (exponent rescaling). The Simple FlashAttention puzzle applies this trick to QK^T·V as is.

### 2. Dequantize-matmul right after load (fused-dequant-mma-gemm)
The quantized Matmul puzzle loads 4-bit packed weights and scale·shift as blocks, unpacks them inside the block, and feeds them straight into `tl.dot`. The dequantized weights are not written back to HBM.

## Verification and measurement
Compared with a reference function per puzzle (interpreter).

## Training speedup application
- Catch mask and boundary bugs in Triton kernels on the CPU first with the interpreter (useful in a shared-GPU environment).

Evidence: https://github.com/srush/Triton-Puzzles/blob/4d794abed02292081500ebf4b1e35cd5fc5fb019/Triton-Puzzles.ipynb
