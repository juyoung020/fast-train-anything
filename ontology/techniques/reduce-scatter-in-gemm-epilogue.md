# GEMM 에필로그에서 타일 결과를 해당 랭크 버퍼로 바로 원격 쓰기(GEMM+ReduceScatter 융합) (`reduce-scatter-in-gemm-epilogue`)

- 분류: `communication-overlap`
- 병목: `communication`, `memory-roundtrip`
- 사용 저장소: 1개

## 사례

### [bytedance/flux](../../analyses/bytedance__flux.md)

- 근거: [src/gemm_rs/epilogue_reduce_scatter.hpp · reduce scatter epilogue](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/src/gemm_rs/epilogue_reduce_scatter.hpp), [src/gemm_rs/epilogue_vectorized_reduce_scatter.hpp · vectorized reduce scatter epilogue](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/src/gemm_rs/epilogue_vectorized_reduce_scatter.hpp), [docs/design.md · MLP layer1: GEMM + ReduceScatter](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/docs/design.md)
- 효과: claim: GEMM+RS 17.664ms→5.730ms(L20, TP8); source: docs/performance.md; conditions: M=4096,K=12288,N=49152 fp16
- 학습에 쓰는 법: TP 의 두 번째 GEMM(row-parallel) 출력 reduce-scatter 를 별도 NCCL 호출 없이 에필로그에서 끝낸다.
- 함정: Hopper 의 지속(persistent) 워프 특화 커널에선 에필로그에 원격 I/O 를 넣으면 TMA·MMA 비동기 파이프라인에 긴 거품이 생긴다 — Comet 은 별도 워프/CTA(gather_rs_ctas)로 분리(design.md)
- 함정: PCIe 기기는 전용 swizzle(threadblock_swizzle_pcie)·ring reduce 로 토폴로지별 경로가 다르다

