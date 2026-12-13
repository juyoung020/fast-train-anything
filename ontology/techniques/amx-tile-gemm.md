# AMX tile layout TMM0-2=A (3 x 16 rows), TMM3=B, TMM4-6=C: one B tile reused by 3 A tiles, tdpbssd/tdpbf16ps accumulate (`amx-tile-gemm`)

- Category: `tensor-cores`
- Bottleneck: `compute-bound`, `instruction-throughput`, `memory-bandwidth`
- Repositories: 2

Also known as: AMX tile layout TMM0-2=A (3 x 16 rows), TMM3=B, TMM4-6=C — one B tile reused by 3 A tiles, accumulate with tdpbssd/tdpbf16ps / AMX tiles (tmm0~7, 16 rows x 64B) — ldtilecfg, interleaved tileloadd for A/B reuse, tdpbssd accumulation

## Cases

### [intel/optimization-manual](../../analyses/intel__optimization-manual.md)

- Evidence: [chap20/ex10/amx_interleaved_gemm_ass.s · amx_interleaved_gemm_ass](https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap20/ex10/amx_interleaved_gemm_ass.s), [chap20/ex10/gemm/amx_interleaved_gemm.hpp · tc conf (palette 1, rows 16, cols 64 x 7 tiles)](https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap20/ex10/gemm/amx_interleaved_gemm.hpp)
- Use in training: INT8/BF16 policy inference/training GEMMs on the tile engine on Sapphire Rapids and later CPUs
- Pitfalls: 4 accumulator tiles + 2 A + 1 B = 7 of 8 tiles used
- Pitfalls: B must be relaid in VNNI layout (4-byte groups) (chap20/ex22~25 flat_to_vnni)

```
tileloadd tmm6, [r9 + r11*1]          ; B(n0,k0)
tileloadd tmm4, [r8 + r11*1]          ; A(m0,k0)
tilezero  tmm0
tdpbssd   tmm0, tmm4, tmm6            ; C00 += A0*B0
tileloadd tmm5, [r8 + r11*1 + 2048]   ; A(m1,k0)
tilezero  tmm1
tdpbssd   tmm1, tmm5, tmm6            ; C10 += A1*B0 (reuse B)
```

### [kvcache-ai/ktransformers](../../analyses/kvcache-ai__ktransformers.md)

- Evidence: [kt-kernel/operators/amx/la/amx_kernels.hpp · GemmKernel133::config, GemmKernel133::run_full_tile, dpb133](https://github.com/kvcache-ai/ktransformers/blob/48c983a37f7896a4f1956c0f6a2bc5963b32232f/kt-kernel/operators/amx/la/amx_kernels.hpp)
- Use in training: While the GPU is busy, run parts of the policy or experts on CPU (AMX-capable Xeon) in int8/bf16
- Pitfalls: B must be pre-reordered in VNNI block (4-byte group) order for tile loads to line up (set_row_col(3, TILE_K/VNNI_BLK, TILE_N*VNNI_BLK))
- Pitfalls: Tile config (ldtilecfg) is per-thread state, so each worker thread must call config()

```
//   3
// 0 4
// 1 5
// 2 6
_tile_loadd(0, a, lda); _tile_loadd(1, a + lda*TILE_M, lda); _tile_loadd(2, a + lda*TILE_M*2, lda);
_tile_loadd(3, b, ldb);
_tile_dpbssd(4, 0, 3); _tile_dpbssd(5, 1, 3); _tile_dpbssd(6, 2, 3);
```

