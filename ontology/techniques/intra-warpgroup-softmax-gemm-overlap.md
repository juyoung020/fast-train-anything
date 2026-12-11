# 워프그룹 내 2단 파이프라인 — 반복 n 의 QK^T GEMM 과 n+1 의 PV GEMM 을 비동기 발행하고 그 사이 softmax (`intra-warpgroup-softmax-gemm-overlap`)

- 분류: `async-pipelining`
- 병목: `latency-bound`, `register-pressure`, `tensor-core-underuse`
- 사용 저장소: 1개

## 사례

### [Dao-AILab/flash-attention](../../analyses/Dao-AILab__flash-attention.md)

- 근거: [hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp · mma (fwd_step, IntraWGOverlap, RescaleOBeforeGemm)](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp)
- 학습에 쓰는 법: 두 GEMM 사이 원소별 연산이 끼는 커널(어텐션, MLP+활성화)은 다음 반복 GEMM 을 미리 발행해 겹친다
- 함정: S 와 O 누산기·P 가 동시에 살아 레지스터 압박 — headdim>128 은 O 재스케일을 GEMM 전으로 옮김(RescaleOBeforeGemm)

```
// Each step does gemm0 for iter n_block, gemm1 for iter n_block + 1, and softmax for iter n_block.
flash::gemm</*zero_init=*/true, /*wg_wait=*/-1>(tiled_mma_qk, tSrQ, tSrK(...), tSrS);
flash::gemm</*zero_init=*/false, /*wg_wait=*/-1>(tiled_mma_pv, tOrP, tOrV(...), tOrO);
warp_scheduler_barrier_arrive();
warpgroup_wait<1>();                      // QK 만 끝나면 softmax 시작, PV 는 계속 진행
pipeline_k.consumer_release(smem_pipe_read);
... online_softmax(tSrS) ...
```

