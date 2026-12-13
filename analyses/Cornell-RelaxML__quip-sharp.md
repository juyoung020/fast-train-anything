# Cornell-RelaxML/quip-sharp

## Overview
QuIP#: PTQ for 2~4-bit weights only. (1) incoherence processing with a random Hadamard transform (RHT), (2) an 8-dimensional vector codebook based on the E8 lattice (E8P), (3) fine-tuning during quantization. Includes a dedicated GEMV kernel for inference and a CUDA Graph wrapper. Development stopped (successor QTIP).

## Speed claims
| Method | 2-7B | 2-70B | Source |
|---|---|---|---|
| FP16 | 57.7 tok/s | OOM | README.md (RTX 6000 Ada) |
| AQLM 2-bit | 81.1 | 8.72 | ibid. |
| QuIP# 2-bit | 176 | 21.9 | ibid. |

## Techniques
### 1. RHT incoherence (`lib/algo/quip.py`)
`W ← H_m diag(SV) W diag(SU) H_nᵀ`, and H too. Random signs + Hadamard is O(n log n). Optionally rescale by the fourth root of diag(H)/diag(WᵀW).

### 2. E8P codebook decode (`quiptools_e8p_gemv.cu`)
- One 8-dimensional vector = a 16-bit code: the low 8 bits index a 256-entry absolute-value table (each entry packs 8 nibbles into one uint32), and the high bits give 7 signs + parity (computed by XOR folding).
```cpp
s = s ^ (s >> 4); s = s ^ (s >> 8); s = s ^ (s >> 16);   // parity
x = codebook_abs[(a >> 0) & 255];
x = x ^ ((s & 0x11111111) * 14);                          // sign
w00 = add_as_half2(mask_lop3(x << 4, XMASK, WMASK), o);   // nibble → half2 (magic exponent)
```
- The table is 1KB, so it stays resident in cache. The unpacked half2 goes straight into the `mma.sync.m16n8k16` input.
- Remnants of a commented-out cp.async double buffer: apparently tried, but direct loads were better (estimated).

### 3. BlockLDLQ + fine-tuning
Block decomposition of the Hessian LDL corrects error per vector (equivalent to GPTQ). Continuous parameters such as sign vectors and scales are then fine-tuned per layer and end to end. The Hessian is accumulated in FP64.

### 4. CUDA Graph wrapper (`lib/utils/graph_wrapper.py`)
On the first call, warm up on a side stream → record with `torch.cuda.graph` → afterwards copy into static inputs and replay.

## Use in training
- Ultra-low-bit deployment: at the same bit width, a lattice vector codebook has smaller error than scalar INT2, and decode is also fast if the table is small.
- Small policy-network rollout inference uses a class wrapper with CUDA Graph.

## Anti-patterns
- A large codebook (2^16 entries) is slow because decode cannot hit the cache (the README table shows a gap of 2x or more versus AQLM).
- Editor swap files and egg-info were committed.

## Sources
- https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quiptools/quiptools_e8p_gemv.cu
- https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/codebook/latticee8_padded12.py
- https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/algo/quip.py
- https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/utils/graph_wrapper.py
