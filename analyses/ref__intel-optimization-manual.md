# Reference document: Intel 64 and IA-32 Architectures Optimization Reference Manual

Sources:
- https://www.intel.com/content/www/us/en/developer/articles/technical/intel64-and-ia32-architectures-optimization.html
- Modified document edition 051 (2026-10): https://cdrdv2-public.intel.com/930023/355308-051-optimization-reference-manual-changes-doc.pdf
- Example code: intel/optimization-manual (archived, 0BSD)

## Key points (chapters checked with the example code)
- AVX-512:
  - opmask zero masking versus merge masking (merging creates a dependency on the previous value), handling tails with masks.
  - `vrcp14ps/pd` + one FMA Newton-Raphson iteration computes division and square root only to the needed precision.
- AoS↔SoA: transpose with shuffles and permutes to turn an array of structures into a SIMD-friendly layout.
- AMX: tile GEMM into tile registers (TILECFG, 16 rows × 64B) with `tdpbf16ps`/`tdpbssd`. Tile load order and buffer reuse are the key.
- VNNI: `vpdpbusd` accumulates 4 int8 dot products in one instruction.
- Kernels per CPU feature level (cpuid dispatch).

## Linked techniques
- reciprocal-newton-raphson, masked-tail-handling, aos-soa-shuffle-transpose, amx-tile-gemm, vnni-dot-product, isa-feature-tiered-kernels → intel__optimization-manual.yaml
