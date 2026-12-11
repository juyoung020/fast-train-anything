# 워프 특화 — TMA 생산자 워프그룹 + wgmma 소비자 워프그룹 2개, 핑퐁(서로 다른 타일, 에필로그와 MMA 겹침) (`warp-specialized-pingpong`)

- 분류: `async-pipelining`
- 병목: `latency-bound`, `tensor-core-underuse`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: tl.range(..., warp_specialize=True) — 컴파일러 자동 워프 특화(로드/MMA/softmax 분할) / 워프 특화 — TMA 생산자 워프그룹 + wgmma 소비자 워프그룹 2개, 핑퐁(서로 다른 타일, 에필로그와 MMA 겹침)

## 사례

### [NVIDIA/cutlass](../../analyses/NVIDIA__cutlass.md)

- 근거: [include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_pingpong.hpp · math_wg_order_barrier / WarpGroupRole](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_pingpong.hpp), [media/docs/cpp/efficient_gemm.md · Warp-Specialized Persistent Ping-Pong kernel design](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/media/docs/cpp/efficient_gemm.md)
- 학습에 쓰는 법: 큰 학습 GEMM(H100+) 은 핑퐁/협력형 커널을 프로파일러로 비교해 고르고, 커스텀 융합 커널도 로드 전담 워프 + 계산 워프 구조로 설계
- 함정: 협력형(cooperative)은 두 소비자가 한 타일을 M 으로 반분 → 큰 타일·낮은 레지스터 압박, 핑퐁은 타일별 교대 → 에필로그 숨김. 문제 크기에 따라 선택
- 함정: TMA store 가 끝나기 전에 순서 배리어를 넘기면 다음 소비자가 smem 을 덮어씀(store_tail 대기 필요)

```
// Order two Math WG's MMA one after the other, helps hide Epilogue
math_wg_order_barrier.wait();
collective_mainloop.mma(mainloop_pipeline, ..., accumulators, k_tile_count, ...);
math_wg_order_barrier.arrive();     // 다음 소비자 WG 의 MMA 시작 신호
collective_mainloop.mma_tail(...);
math_wg_order_barrier.wait();       // 에필로그도 순서대로 → 한쪽 에필로그 중 다른 쪽은 MMA
```

### [triton-lang/triton](../../analyses/triton-lang__triton.md)

- 근거: [lib/Dialect/TritonGPU/Transforms/WarpSpecialization/AutomaticWarpSpecialization.cpp · AutomaticWarpSpecialization](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/lib/Dialect/TritonGPU/Transforms/WarpSpecialization/AutomaticWarpSpecialization.cpp), [python/tutorials/06-fused-attention.py · tl.range(lo, hi, BLOCK_N, warp_specialize=warp_specialize)](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/06-fused-attention.py), [python/tutorials/gluon/08-warp-specialization.py · Gluon 수동 워프 특화](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/gluon/08-warp-specialization.py)
- 학습에 쓰는 법: Hopper/Blackwell 에서 Triton 커널 루프에 warp_specialize 를 켜 보고 측정
- 함정: Blackwell 에서 acc 재스케일을 두 절반으로 나눠야(split/join) 레지스터 압박 완화 — 튜토리얼 분기 참고

```
for start_n in tl.range(lo, hi, BLOCK_N, warp_specialize=warp_specialize):
```

