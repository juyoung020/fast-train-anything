# IST-DASLab/marlin

## Overview
A single FP16 activation x INT4 (symmetric, group 128 or per-column) weight matmul kernel. One `marlin/marlin_cuda_kernel.cu` file (about 820 lines) contains all the Ampere-generation tricks for "filling every resource at once". Unlike existing 4-bit kernels that stop at batch 1, it keeps the theoretical limit (3.87x) up to batch 16~32. The original of the Marlin family used by vLLM, GPTQModel and llm-compressor.

## Speed claims
| Claim | Source | Condition |
|---|---|---|
| Nearly 4x versus FP16 (theoretical 3.87x), up to batch 16~32 | README.md | A10, groupsize 128, shown in a figure |
| Relative speed holds even at a locked base clock (other kernels drop) | README.md | sustained.png |

## Techniques
### 1. lop3 + magic-number dequantization (`dequant`)
- Bottleneck: dequantization instructions starve the tensor-core pipeline.
- Implementation: take 4 nibbles from one int32 and OR them with the exponent bits of `0x6400` (FP16 1024) → an FP16 of the `1024+q` form comes out directly. The `-8` zero point and the subtraction of 1024 are folded into the `SUB=0x6408` and `MUL/ADD` constants, finishing with one `hsub2`/`hfma2` each.
```cpp
int lo = lop3<(0xf0 & 0xcc) | 0xaa>(q, LO, EX);
frag_b[0] = __hsub2(lo, SUB);          // 0x64086408
frag_b[1] = __hfma2(hi, MUL, ADD);     // the upper nibble sits at the 16x position, so MUL=1/16
```
- Pitfall: the compiler sometimes cannot merge into LOP3, so it is forced with inline PTX.

### 2. Offline rearrangement (`Layer.pack`, `_get_perms`)
Weights are permuted from 16x16 tiles into the mma.m16n8k16 B-fragment order, with 8 nibbles interleaved `[0,2,4,6,1,3,5,7]`. At run time the dequantization result is directly the FragB register.

### 3. Memory hierarchy
- Weights: `cp.async.cg ... L2::cache_hint` + `createpolicy.fractional.L2::evict_first`, so data that is read once and discarded does not pollute L2.
- Activation A: almost always comes from L2 and is reused several times from registers; shared memory uses an XOR swizzle (`transform_a`) for zero ldmatrix bank conflicts. The conversion addresses are static because the loops are fully unrolled, so they are precomputed into an array.
- 4-stage cp.async pipeline (`STAGES=4`, 96KB shared memory) + shared→register double buffer, `cp_async_wait<stages-2>`.

### 4. Partitioning and reduction
- Within a block: 8 warps (4 schedulers per SM x 2), the same output tile is split along k and computed, then reduced through a shared-memory log.
- Across blocks: "striped" partitioning (similar to Stream-K): each SM gets the same number of tiles, crossing column slices. The global reduction is serialized with a lock + `ld.global.acquire`/`red.relaxed`, written in FP16 to the output buffer (L2-resident) and summed in FP32.
- For large batches, several batch-64 problems are run in parallel by remapping pointers (`max_par`).

### 5. Compile-time constants
Only the useful combinations are built, from `template<threads, thread_m_blocks, thread_n_blocks, thread_k_blocks, stages, group_blocks>` + `CALL_IF`. Small batches use thread_k=128 (split first), large batches 64.

## Use in training
- Applies directly to structures such as QLoRA and low-bit policy inference where "weight streaming is the bottleneck and activations are small".
- Checklist when writing hand kernels: evict_first for read-once data, L2 and registers for reused data, static addresses, an even number of pipeline stages, striped partitioning.

## Verification and measurement
- `test.py`: random INT4 weights compared with a reference dequantized matmul, multiple tile combinations.
- `bench.py`: no sync between iterations (hides launch cost), a 1 s pause between measurements to avoid throttling, GB/s computed from actual bytes (4 bits + scale).

## Anti-patterns
- Measuring only batch 1 and calling it "4x" picks a kernel that falls apart in real serving (batch 16+).
- Not measuring sustained performance at a locked clock misleads you with numbers that benefited from the boost clock.

## Sources
- https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/marlin/marlin_cuda_kernel.cu
- https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/marlin/__init__.py
- https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/bench.py
- https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/test.py
