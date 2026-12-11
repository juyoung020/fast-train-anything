# X·Xᵀ 같은 대칭 출력은 대각선 위 타일만 계산하고 레지스터 타일을 전치 저장으로 아래 삼각형 채움(GEMM 일 절반) (`symmetric-gram-triangle-gemm`)

- 분류: `tensor-cores`
- 병목: `compute-bound`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [KellerJordan/modded-nanogpt](../../analyses/KellerJordan__modded-nanogpt.md)

- 근거: [track_1_short/perf/kernels/polar_express.py · XXT_kernel / XTX_kernel / ba_plus_cAA](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/kernels/polar_express.py)
- 학습에 쓰는 법: Gram 행렬·공분산·Shampoo/SOAP 전처리기처럼 대칭 곱이 핫패스면 절반만 계산.
- 함정: 타일 설정은 H100 오토튠 결과를 K별로 하드코딩(K=768 → 128x128x64, stages 4, warps 8).

```
skip_block_below_diag = (LOWER_UPPER == 0) and (n_idx + BLOCK_SIZE_N <= m_idx)
if skip_block_below_diag or skip_block_above_diag: return
...
accumulator = tl.dot(a, at, accumulator)
tl.store(c_ptrs, output, mask=c_mask)
tl.store(c_ptrs_t, output.T, mask=c_mask_t)   # mirrored
```

