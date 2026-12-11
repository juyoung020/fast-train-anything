# 인과·국소 마스크가 필요한 블록만 마스크 반복, 나머지는 마스크 없는 반복 (`mask-only-boundary-tiles`)

- 분류: `divergence`
- 병목: `branch-divergence`, `instruction-throughput`
- 사용 저장소: 2개

다른 이름: 인과 마스크를 대각선 블록에만 적용(STAGE 분리) — 비대각 블록은 마스크 없는 빠른 경로 / 인과·국소 마스크가 필요한 블록만 마스크 반복, 나머지는 마스크 없는 반복

## 사례

### [Dao-AILab/flash-attention](../../analyses/Dao-AILab__flash-attention.md)

- 근거: [hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp · n_block_min_causal_local_mask 루프 분리](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp)
- 학습에 쓰는 법: 경계 타일만 마스크 경로로

```
for (; n_block >= n_block_min_causal_local_mask; --n_block) { fwd_step(n_block, mask_fn, true_type{}); }
// 이후 블록은 마스크·inf 검사 없이
```

### [triton-lang/triton](../../analyses/triton-lang__triton.md)

- 근거: [python/tutorials/06-fused-attention.py · _attn_fwd (STAGE & 1 / STAGE & 2)](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/06-fused-attention.py)
- 학습에 쓰는 법: 패딩·종료 마스크가 있는 배치 커널도 경계 블록만 마스크 경로로 분리
- 함정: 대각 블록 처리에 BLOCK_M >= BLOCK_N 가정(keep 필터)

```
if STAGE == 1:   lo, hi = 0, start_m * BLOCK_M                 # 완전 아래쪽 블록: 마스크 없음
elif STAGE == 2: lo, hi = start_m * BLOCK_M, (start_m + 1) * BLOCK_M   # 대각 블록만 tl.where 마스크
```

