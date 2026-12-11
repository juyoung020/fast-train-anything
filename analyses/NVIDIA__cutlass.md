# NVIDIA/cutlass 분석

## 개요
GEMM·합성곱·어텐션의 CUDA C++ 템플릿 라이브러리. CUTLASS 3 부터 CuTe(레이아웃 대수), 4 부터 Python CuTe DSL. Hopper/Blackwell 의 워프 특화·TMA·wgmma·tcgen05 를 쓰는 커널의 원본 구현이며 FlashAttention-3, DeepGEMM, ThunderKittens, QuACK 등이 이 설계를 따른다. 읽은 커밋 `4c30781`.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| "nearly optimal utilization of peak theoretical throughput" | README.md | 수치는 그림에만(H100 3.5.1, SM100 3.8) |

## 기법 (레지스터·메모리 계층 순)
1. **계층 타일 루프** (`media/docs/cpp/efficient_gemm.md`) — CTA 타일(메인루프 1회=1 stage, 언롤 안 함) → 워프 타일(CtaTileK 전체 언롤) → MMA 명령. 누산기가 레지스터 절반 이상 → occupancy 가 낮으니 지연은 파이프라인으로 숨긴다.
2. **스위즐 smem 레이아웃** (`include/cute/swizzle.hpp::Swizzle::apply`) — `offset ^ ((offset & yyy_msk) >> shift)`. sm80 예제는 `Swizzle<3,3,3>`. 패딩 없이 뱅크 충돌 제거, TMA/wgmma 하드웨어 스위즐(128B 등)과 일치.
3. **cp.async 다단 파이프라인 + ldmatrix + mma.sync** (`examples/cute/tutorial/sgemm_sm80.cu`) — `SM80_CP_ASYNC_CACHEALWAYS<uint128_t>` 로 128비트 비동기 복사, `cp_async_wait<K_PIPE_MAX-2>()` 로 stage 하나만 기다림, `SM75_U32x4_LDSM_N`(ldmatrix x4), `SM80_16x8x16` MMA. RTX 30/40 급의 최상 경로.
4. **Hopper TMA + wgmma 메인루프** (`collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp`):
   ```cpp
   pipeline.producer_acquire(smem_pipe_write);
   copy(tma_load_a.with(*tma_barrier, mcast_mask_a), tAgA(_,_,_,*k_tile_iter), tAsA(_,_,_,write_stage));
   ...
   pipeline.consumer_wait(smem_pipe_read, barrier_token);
   warpgroup_arrive(); cute::gemm(...); warpgroup_commit_batch();
   warpgroup_wait<K_PIPE_MMAS>();   // wgmma 1개는 진행 중으로 둔다
   pipeline.consumer_release(smem_pipe_release);
   ```
   TMA 기술자 프리페치, 클러스터 멀티캐스트 마스크로 이웃 CTA 에 한 번에 적재.
5. **워프 특화 핑퐁** (`kernel/sm90_gemm_tma_warpspecialized_pingpong.hpp`) — 생산자 WG 1 + 소비자 WG 2. `math_wg_order_barrier` 로 두 소비자의 MMA·에필로그를 교대 → 한쪽 에필로그 동안 다른 쪽이 텐서코어 사용. 협력형은 두 소비자가 한 타일을 M 으로 반분(레지스터 압박↓, 큰 타일).
6. **레지스터 재할당** — 생산자 `warpgroup_reg_dealloc<40>`, 소비자 `warpgroup_reg_alloc<232>`(압박 심하면 24/240).
7. **지속 커널 + 타일 스케줄러** (`sm90_tile_scheduler.hpp`) — SM 수 만큼 CTA, `fetch_next_work` 로 타일 순회. 래스터 순서(AlongM/N)와 `log_swizzle_size` 로 L2 재사용.
8. **Stream-K / split-K** (`sm90_tile_scheduler_stream_k.hpp`) — K 반복을 SM 에 균등 배분, 경계 타일은 fixup 리덕션(또는 별도 리덕션 유닛). splits>1 이면 고전 split-K.
9. **에필로그 융합 EVT** (`epilogue/fusion/operations.hpp`) — `LinCombPerRowBiasEltActAux` 등: alpha·beta·바이어스·활성화·보조 출력을 누산기에서 바로.
10. **PDL** — 마지막 타일에서 `launch_dependent_grids()` 로 다음 커널 조기 시작 힌트.

## 검증·측정
- `cutlass_profiler`: warmup 10회 기본, 반복/시간 지정, cuBLAS 등 검증 공급자와 대조.
- `test/unit/gemm/device` 장치별 단위 테스트.

## 반면교사
- TMA store 완료 대기(store_tail) 없이 순서 배리어를 넘기면 smem 덮어쓰기(코드 주석).
- 레지스터 재할당 합계가 SM 한도를 넘으면 실패.

## 학습에 쓰는 법
- 학습 GEMM 형상은 cutlass_profiler 로 핑퐁/협력형/Stream-K 를 비교해 고정.
- Linear+bias+활성화는 EVT 에필로그로 융합.
- 커스텀 커널(시뮬 스텝, 손실 계산)도 "로드 워프 + 계산 워프 + 다단 smem 링 + mbarrier" 구조를 그대로 빌려 쓴다.

## 출처
- https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/media/docs/cpp/efficient_gemm.md
- https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_pingpong.hpp
- https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp
- https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/gemm/kernel/sm90_tile_scheduler.hpp
- https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/gemm/kernel/sm90_tile_scheduler_stream_k.hpp
- https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cute/swizzle.hpp
- https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/examples/cute/tutorial/sgemm_sm80.cu
- https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/epilogue/fusion/operations.hpp
- https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/media/docs/cpp/profiler.md
