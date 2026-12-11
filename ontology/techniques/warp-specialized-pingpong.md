# 워프 특화 — TMA 생산자 워프그룹 + wgmma 소비자 워프그룹 2개, 핑퐁(서로 다른 타일, 에필로그와 MMA 겹침) (`warp-specialized-pingpong`)

- 분류: `async-pipelining`
- 병목: `gpu-idle`, `latency-bound`, `register-pressure`, `tensor-core-underuse`
- 사용 저장소: 5개

다른 이름: FA3 생산자 워프(TMA) + 소비자 워프그룹 2~3개, 명명 배리어로 워프그룹 간 GEMM 교대(softmax 와 상대 GEMM 겹침) / tl.range(..., warp_specialize=True) — 컴파일러 자동 워프 특화(로드/MMA/softmax 분할) / 메모리 스레드(워프그룹) 1 + 계산 워프그룹 2, 계산 스레드는 RHS 열을 나눠 같은 LHS 공유, 누산기는 compute_context 안에서만 생성 / 생산자 워프그룹(TMA 로더) 1 + 소비자 워프그룹 3, 세마포어(mbarrier) 링으로 K/V 다단 버퍼 / 워프 특화 — TMA 생산자 워프그룹 + wgmma 소비자 워프그룹 2개, 핑퐁(서로 다른 타일, 에필로그와 MMA 겹침)

## 사례

### [Dao-AILab/flash-attention](../../analyses/Dao-AILab__flash-attention.md)

- 근거: [hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp · warp_scheduler_barrier_sync / warp_scheduler_barrier_arrive](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp)
- 학습에 쓰는 법: 지수함수(MUFU)처럼 느린 비행렬 연산이 있는 융합 커널은 워프그룹 교대로 텐서코어를 쉬지 않게 한다
- 함정: UseSchedulerBarrier 는 FP16 headdim<=128 / FP8 headdim>=128 일 때만 켬 — 조건 밖에선 오히려 손해

```
int const next_WG = NumMmaWarpGroups == 2 ? 1 - cur_WG : (cur_WG < NumMmaWarpGroups - 1 ? cur_WG + 1 : 0);
cutlass::arch::NamedBarrier::arrive(2 * NumThreadsPerWarpGroup, WarpSchedulerWG1 + next_WG);
```

### [HazyResearch/ThunderKittens](../../analyses/HazyResearch__ThunderKittens.md)

- 근거: [kernels/attention/mha_h100/mha_h100.cu · attend_ker (CONSUMER_WARPGROUPS=3, k_smem_arrived, compute_done)](https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/kernels/attention/mha_h100/mha_h100.cu), [kernels/gemm/educational_b200/README.md · Level 07](https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/kernels/gemm/educational_b200/README.md)
- 효과: claim: B200 GEMM 293 → 731 TFLOPs; source: kernels/gemm/educational_b200/README.md; conditions: 4096^3 BF16, Level 06→07
- 학습에 쓰는 법: 학습용 커스텀 커널을 로더 워프 + 계산 워프 + 세마포어 링으로 구조화
- 함정: 위상 비트((idx/stages)%2)를 틀리면 교착 또는 경쟁

```
warp::tma::load_async(k_smem[(kv_idx+1)%K::stages], g.k, kv_tile_idx, k_smem_arrived[(kv_idx+1)%K::stages]);
wait(compute_done[(kv_idx)%K::stages], (kv_idx/K::stages)%2);     // 생산자: 소비 완료 대기
...
wait(k_smem_arrived[(kv_idx)%K::stages], (kv_idx/K::stages)%2);   // 소비자: 도착 대기
warpgroup::mm_ABt(att_block, q_smem[warpgroupid], k_smem[(kv_idx)%K::stages]);
if(warpgroup::laneid() == 0) arrive(compute_done[(kv_idx)%K::stages], 1);
```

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

### [jax-ml/jax-triton](../../analyses/jax-ml__jax-triton.md)

- 근거: [https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/jax/experimental/pallas/ops/gpu/hopper_matmul_mgpu.py · emit_pipeline_warp_specialized (num_compute_wgs=2)](https://github.com/jax-ml/jax-triton/blob/7ce90968589e0a6ff0ce1dfe6a760299704cf262/https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/jax/experimental/pallas/ops/gpu/hopper_matmul_mgpu.py)
- 학습에 쓰는 법: 큰 배치 정책·가치망 GEMM 커널의 표준 구조
- 함정: 누산기를 메모리 스레드 쪽에서 만들면 그 스레드 레지스터를 낭비해 스필

### [triton-lang/triton](../../analyses/triton-lang__triton.md)

- 근거: [lib/Dialect/TritonGPU/Transforms/WarpSpecialization/AutomaticWarpSpecialization.cpp · AutomaticWarpSpecialization](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/lib/Dialect/TritonGPU/Transforms/WarpSpecialization/AutomaticWarpSpecialization.cpp), [python/tutorials/06-fused-attention.py · tl.range(lo, hi, BLOCK_N, warp_specialize=warp_specialize)](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/06-fused-attention.py), [python/tutorials/gluon/08-warp-specialization.py · Gluon 수동 워프 특화](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/gluon/08-warp-specialization.py)
- 학습에 쓰는 법: Hopper/Blackwell 에서 Triton 커널 루프에 warp_specialize 를 켜 보고 측정
- 함정: Blackwell 에서 acc 재스케일을 두 절반으로 나눠야(split/join) 레지스터 압박 완화 — 튜토리얼 분기 참고

```
for start_n in tl.range(lo, hi, BLOCK_N, warp_specialize=warp_specialize):
```

