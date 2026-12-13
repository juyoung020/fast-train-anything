# turboderp-org/exllamav3 — quantized inference on consumer GPUs

## Overview
The successor to exllamav2. EXL3 = a simplified version of QTIP (trellis-code quantization). Conversion computes the Hessian on the fly and uses a fused Viterbi kernel in one pass (README). Kernel-level tricks are extremely dense.

## Techniques
1. **Computed codebook** (`quant/codebook.cuh`): multiply the index by a constant to hash → `lop3.b32 x, 0x8fff8fff, 0x3b603b60, 0x6a` makes two fp16 bit patterns in a single instruction and adds them (cb0/cb1), or dp4a(x, 0x01010101, 0x6400) pins a byte sum into the fp16 mantissa and scales with hfma (cb2). With no table lookup, there is no shared-memory or L1 pressure.
2. **Re-measuring instructions per generation**: the forced sm_86 MAD was fast on an old nvcc but ~4% slower on CUDA 13.2, so it is left as a hook. vabsdiff4 is emulated on Blackwell → dp4a.
3. **KV quantization** (`cache/q_cache_kernels.cuh`): a warp is 32 × 4 groups, an in-register H4 + a subgroup-shuffle H8 Hadamard, 1/sqrt(32) scale, midpoint grid, bit-plane packing.
4. **Gumbel-max fused sampling** (`generator/sampling_fused.cu`): min-P, temperature and sampling in one pass without softmax. Determinism by the lowest index on ties. top-K/top-P use histogram selection (mode 3).
5. **Graph argument patching** (`graph.cu`): record_param records the positions of arguments that will change, and at launch only nodes that changed by memcmp are updated. Off by default on ROCm.

## Use in training
- Discrete-action RL sampling = one Gumbel-max kernel. A step-loop graph patches only pointers.

## Anti-patterns
- An asm workaround can become a loss when the compiler changes: re-measure for each version.

## Sources
- https://github.com/turboderp-org/exllamav3/blob/896a4f1213ce48138cc5837a6417d41cf5d4bf33/exllamav3/exllamav3_ext/quant/codebook.cuh
- https://github.com/turboderp-org/exllamav3/blob/896a4f1213ce48138cc5837a6417d41cf5d4bf33/exllamav3/exllamav3_ext/cache/q_cache_kernels.cuh
- https://github.com/turboderp-org/exllamav3/blob/896a4f1213ce48138cc5837a6417d41cf5d4bf33/exllamav3/exllamav3_ext/generator/sampling_fused.cu
- https://github.com/turboderp-org/exllamav3/blob/896a4f1213ce48138cc5837a6417d41cf5d4bf33/exllamav3/exllamav3_ext/generator/gumbel.cu
- https://github.com/turboderp-org/exllamav3/blob/896a4f1213ce48138cc5837a6417d41cf5d4bf33/exllamav3/exllamav3_ext/graph.cu
- https://github.com/turboderp-org/exllamav3/blob/896a4f1213ce48138cc5837a6417d41cf5d4bf33/README.md
