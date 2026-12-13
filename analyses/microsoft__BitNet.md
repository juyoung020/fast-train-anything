# microsoft/BitNet

## Overview
The official inference framework bitnet.cpp for 1.58-bit (ternary) LLMs. On top of llama.cpp it adds ternary-specific CPU kernels (I2_S, TL1, TL2) and GPU kernels. Ternary-weight models are assumed to have been trained as BitNet b1.58 from the training stage.

## Speed claims
| Claim | Source | Condition |
|---|---|---|
| ARM 1.37~5.07x, energy savings 55.4~70.0% | README.md | versus full precision |
| x86 2.37~6.17x, energy savings 71.9~82.2% | README.md | |
| 100B model 5~7 tok/s on a single CPU | README.md | |
| 1.15~2.1x from adding the parallel kernel | README.md | versus the previous implementation |
| 2048³ GEMM 173.2 → 93.3 ms | src/README.md | EPYC 7V13, 1 thread |

## Techniques
### 1. I2_S W2A8 (`src/ggml-bitnet-mad.cpp`)
4 weights per byte. The 256 bits loaded once are unpacked into 4 registers with `srli 2/4/6` + `and 0x03` and multiplied with INT8 activations `_mm256_maddubs_epi16`. Accumulate 32 times in INT16, then widen to INT32 with `_mm256_madd_epi16(…, 1)`. On ARM, `vdotq_s32`.
```cpp
xq8_2 = _mm256_srli_epi16(xq8_3, 2); xq8_3 = _mm256_and_si256(xq8_3, mask);
xq8_0 = _mm256_maddubs_epi16(xq8_0, yq8_0);
accu  = _mm256_add_epi32(_mm256_madd_epi16(accu32, one16), accu);
```

### 2. TL1/TL2 LUT (`preset_kernels/*/bitnet-lut-kernels-tl1.h`)
`lut_ctor`: the possible partial sums (ternary combinations) for each group of activations are built as an INT8 table (per-tensor scale 127/max). `tbl_impl_M_K`: the upper and lower nibbles of a weight byte are used as `vqtbl1q_s8` indices for a table lookup → `vzipq_s8` → accumulate. No multiplication. `utils/codegen_tl1.py` generates functions with `BM/BBK` constants baked in for each model shape.

### 3. Activation parallel vs weight parallel (`src/README.md`)
Activation parallelism, which amortizes the unpack cost over several activation rows, wins at batch 32+, and weight parallelism wins at batch 1. `tune_gemm_config.py` sweeps `ROW_BLOCK_SIZE/COL_BLOCK_SIZE/PARALLEL_SIZE` by rebuilding and measuring.

### 4. GPU (`gpu/bitnet_kernels`)
`decode_i2s_to_i8s`: lop3 + `0x03030303` mask + `__vsubss4(…, 0x02020202)`, `__dp4a` INT8 dot product. Weights are pre-shuffled with `pack_weight.py`. Per-shape template instances.

## Use in training
- If the policy inference of CPU rollout workers is trained as ternary/2-bit (QAT), it can be multiplied with maddubs/sdot and memory bandwidth greatly reduced.
- The cost of unpacking compressed weights is amortized along the batch axis, and tile constants are swept by measurement per CPU.

## Anti-patterns
The default (activation parallel) is slow at batch 1: measure separately per batch size.

## Sources
- https://github.com/microsoft/BitNet/blob/0b341e582afbf9e1011f24744b554c96a3477eb5/src/ggml-bitnet-mad.cpp
- https://github.com/microsoft/BitNet/blob/0b341e582afbf9e1011f24744b554c96a3477eb5/preset_kernels/bitnet_b1_58-3B/bitnet-lut-kernels-tl1.h
- https://github.com/microsoft/BitNet/blob/0b341e582afbf9e1011f24744b554c96a3477eb5/src/README.md
- https://github.com/microsoft/BitNet/blob/0b341e582afbf9e1011f24744b554c96a3477eb5/gpu/bitnet_kernels/bitnet_kernels.h
- https://github.com/microsoft/BitNet/blob/0b341e582afbf9e1011f24744b554c96a3477eb5/utils/tune_gemm_config.py
