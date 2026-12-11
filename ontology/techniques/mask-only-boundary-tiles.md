# 인과 마스크를 대각선 블록에만 적용(STAGE 분리) — 비대각 블록은 마스크 없는 빠른 경로 (`mask-only-boundary-tiles`)

- 분류: `divergence`
- 병목: `branch-divergence`, `instruction-throughput`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [triton-lang/triton](../../analyses/triton-lang__triton.md)

- 근거: [python/tutorials/06-fused-attention.py · _attn_fwd (STAGE & 1 / STAGE & 2)](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/06-fused-attention.py)
- 학습에 쓰는 법: 패딩·종료 마스크가 있는 배치 커널도 경계 블록만 마스크 경로로 분리
- 함정: 대각 블록 처리에 BLOCK_M >= BLOCK_N 가정(keep 필터)

```
if STAGE == 1:   lo, hi = 0, start_m * BLOCK_M                 # 완전 아래쪽 블록: 마스크 없음
elif STAGE == 2: lo, hi = start_m * BLOCK_M, (start_m + 1) * BLOCK_M   # 대각 블록만 tl.where 마스크
```

