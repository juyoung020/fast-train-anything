# mHC 혼합 행렬 Sinkhorn 정규화를 토큰 블록의 fragment(레지스터)에 올려 행/열 합 반복을 전부 레지스터에서 (`register-resident-sinkhorn`)

- 분류: `kernel-fusion`
- 병목: `launch-overhead`, `memory-roundtrip`
- 사용 저장소: 1개

## 사례

### [deepseek-ai/TileKernels](../../analyses/deepseek-ai__TileKernels.md)

- 근거: [tile_kernels/mhc/sinkhorn_cuda.py · mhc_sinkhorn_fwd_cuda](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/sinkhorn_cuda.py)
- 학습에 쓰는 법: 작은 행렬의 반복 정규화는 반복마다 커널을 띄우지 말고 레지스터에서.

```
for _ in T.serial(repeat - 1):
    T.reduce_sum(comb_frag, row_sum, dim=2)
    ... comb_frag[i, j, k] / (row_sum[i, j] + eps)
    T.reduce_sum(comb_frag, col_sum, dim=1)
```

