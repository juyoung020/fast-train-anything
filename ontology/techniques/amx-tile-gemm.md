# AMX 타일(tmm0~7, 16행x64B) — ldtilecfg, tileloadd 교차 적재로 A/B 재사용, tdpbssd 누산 (`amx-tile-gemm`)

- 분류: `tensor-cores`
- 병목: `compute-bound`, `instruction-throughput`, `memory-bandwidth`
- 사용 저장소: 2개

다른 이름: AMX 타일 배치 TMM0-2=A(16행씩 3개), TMM3=B, TMM4-6=C — B 타일 하나를 A 3개가 재사용, tdpbssd/tdpbf16ps 누산 / AMX 타일(tmm0~7, 16행x64B) — ldtilecfg, tileloadd 교차 적재로 A/B 재사용, tdpbssd 누산

## 사례

### [intel/optimization-manual](../../analyses/intel__optimization-manual.md)

- 근거: [chap20/ex10/amx_interleaved_gemm_ass.s · amx_interleaved_gemm_ass](https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap20/ex10/amx_interleaved_gemm_ass.s), [chap20/ex10/gemm/amx_interleaved_gemm.hpp · tc conf (palette 1, rows 16, cols 64 x 7 tiles)](https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap20/ex10/gemm/amx_interleaved_gemm.hpp)
- 학습에 쓰는 법: Sapphire Rapids 이후 CPU에서 INT8/BF16 정책 추론·학습 GEMM을 타일 엔진으로
- 함정: 누산 타일 4개 + A 2 + B 1 = 타일 8개 중 7개 사용
- 함정: B는 VNNI 배치(4바이트 묶음)로 재배치 필요(chap20/ex22~25 flat_to_vnni)

```
tileloadd tmm6, [r9 + r11*1]          ; B(n0,k0)
tileloadd tmm4, [r8 + r11*1]          ; A(m0,k0)
tilezero  tmm0
tdpbssd   tmm0, tmm4, tmm6            ; C00 += A0*B0
tileloadd tmm5, [r8 + r11*1 + 2048]   ; A(m1,k0)
tilezero  tmm1
tdpbssd   tmm1, tmm5, tmm6            ; C10 += A1*B0 (B 재사용)
```

### [kvcache-ai/ktransformers](../../analyses/kvcache-ai__ktransformers.md)

- 근거: [kt-kernel/operators/amx/la/amx_kernels.hpp · GemmKernel133::config, GemmKernel133::run_full_tile, dpb133](https://github.com/kvcache-ai/ktransformers/blob/48c983a37f7896a4f1956c0f6a2bc5963b32232f/kt-kernel/operators/amx/la/amx_kernels.hpp)
- 학습에 쓰는 법: GPU 가 바쁜 동안 CPU(AMX 있는 Xeon)에서 정책 일부·전문가를 int8/bf16 로 돌린다
- 함정: B 는 VNNI 블록(4바이트 묶음) 순서로 미리 재배치해야 타일 적재가 맞다(set_row_col(3, TILE_K/VNNI_BLK, TILE_N*VNNI_BLK))
- 함정: 타일 설정(ldtilecfg)은 스레드별 상태라 작업 스레드마다 config() 필요

```
//   3
// 0 4
// 1 5
// 2 6
_tile_loadd(0, a, lda); _tile_loadd(1, a + lda*TILE_M, lda); _tile_loadd(2, a + lda*TILE_M*2, lda);
_tile_loadd(3, b, ldb);
_tile_dpbssd(4, 0, 3); _tile_dpbssd(5, 1, 3); _tile_dpbssd(6, 2, 3);
```

