# CoolProp/CoolProp analysis (relevance: partial)
Thermophysical-property C++ library. Commit `fde5289`. The key idea is to replace the expensive EOS with tables and low-rank surrogates.

## Speed claims
| Claim | Source | Condition |
|---|---|---|
| ~300~400 ns/probe (4 outputs), a few µs inside the critical patch | Web/coolprop/SVDSBTL.rst | Apple Silicon, batched fast_evaluate |
| About 4x versus the v4 table method | Web/coolprop/Tabular.rst | Low-level API |

## Techniques
1. **BICUBIC/TTSE table interpolation** `src/Backends/Tabular/`: binary search on a uniform (log) grid, precomputed 16x16 inverse matrix, default 200x200. Cells near the critical point are coarse.
2. **SVDSBTL: region map + low-rank SVD**: 3~7 regions, 200x800 grid with rank 20, per-mode cubic Hermite (C1/C2), log transform for density and transport properties, and the cusp uses the original backend only on a rectangular patch. Disk 7~14 MB, in-memory cache capped at 512 MB.
3. **Stateless batched evaluation** `fast_evaluate`.
4. **Table disk cache**: msgpack+zlib, regenerated when the resolution changes.

## Use in training
Compress aerodynamic/propulsion tables to low rank into the GPU cache, and use the precise model only on singular regions. Table generation uses a hash cache.

## Anti-patterns
High-level API overhead erases the gain from tables.

## Sources
- https://github.com/CoolProp/CoolProp/blob/fde5289a2d1cdc1eebabc7f2837bcac6adda8f3c/Web/coolprop/SVDSBTL.rst
- https://github.com/CoolProp/CoolProp/blob/fde5289a2d1cdc1eebabc7f2837bcac6adda8f3c/Web/coolprop/Tabular.rst
- https://github.com/CoolProp/CoolProp/blob/fde5289a2d1cdc1eebabc7f2837bcac6adda8f3c/src/Backends/Tabular/BicubicBackend.h
