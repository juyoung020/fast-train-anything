# AllGather+GEMM 타일 순서를 내 랭크 조각부터 시작하도록 회전(도착 순서 = 계산 순서) (`comm-fused-tile-scheduler-local-first`)

- 분류: `communication-overlap`
- 병목: `communication`, `gpu-idle`
- 사용 저장소: 2개

다른 이름: AG+GEMM 타일 swizzle(내 랭크·노드 조각부터) / AllGather+GEMM 타일 순서를 내 랭크 조각부터 시작하도록 회전(도착 순서 = 계산 순서)

## 사례

### [ByteDance-Seed/Triton-distributed](../../analyses/ByteDance-Seed__Triton-distributed.md)

- 근거: [python/triton_dist/kernels/nvidia/ag_gemm_threadblock_swizzle.py · threadblock_swizzle_allgather_gemm_kernel](https://github.com/ByteDance-Seed/Triton-distributed/blob/5faca681ba50fd6ac5fc7e99db6b885cdd0add2b/python/triton_dist/kernels/nvidia/ag_gemm_threadblock_swizzle.py)
- 학습에 쓰는 법: Flux 의 CUTLASS 판과 같은 아이디어를 Triton 에서.

### [bytedance/flux](../../analyses/bytedance__flux.md)

- 근거: [src/ag_gemm/sm90_all_gather_gemm_tile_scheduler.hpp · Sm90AGKernelTileScheduler::get_current_work](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/src/ag_gemm/sm90_all_gather_gemm_tile_scheduler.hpp), [src/gemm_rs/tile_scheduler/threadblock_swizzle.hpp · ThreadblockSwizzleStreamKRankOffset::get_tile_offset](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/src/gemm_rs/tile_scheduler/threadblock_swizzle.hpp), [src/ag_gemm/all_gather_swizzle.hpp · nodes_swizzle](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/src/ag_gemm/all_gather_swizzle.hpp)
- 효과: claim: AG+GEMM 16.946ms→5.903ms(L20, TP8); source: docs/performance.md; conditions: M=4096,K=12288,N=49152 fp16
- 학습에 쓰는 법: TP 학습의 QKV·MLP 첫 GEMM 에서 all-gather 를 별도 커널로 기다리지 말고, 자기 조각 타일부터 계산하며 원격 조각 도착을 숨긴다.
- 함정: M 이 world_size·타일 M 의 배수가 아니면 경계 타일이 두 랭크 데이터를 걸쳐 두 플래그를 모두 기다려야 함(data_chunk_id_start != end 경로)
- 함정: 다중 노드는 4노드까지 표로, 그 이상은 공식으로 — 노드 간 같은 원격 랭크에 몰리지 않게 엇갈리는 것이 핵심

```
new_M_idx = (M_idx + scheduler_params.problem_blocks_m_offset)
            % scheduler_params.problem_blocks_m;
// 다중 노드: nodes_swizzle[nnodes/2].swizzle[node_id*nnodes+local_id]
//   4x4 표 {0,3,2,1, 1,0,3,2, ...} 로 노드별 시작점을 엇갈림
```

