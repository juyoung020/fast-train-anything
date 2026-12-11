# databricks/megablocks

- URL: https://github.com/databricks/megablocks
- commit: `952db33d6eac334d22c61e47a0d5d41446298784`
- relevance: core

## 개요

드롭 없는 MoE(dMoE)를 128 블록 희소 행렬 곱으로 재구성해 capacity_factor 와 토큰 버림을 없앰. cub 히스토그램·정렬, 블록 패딩 gather/scatter Triton 커널, grouped GEMM 경로.

## 속도 주장

| 인용 | 하드웨어 | 규모 | 값 |
|---|---|---|---|
| MegaBlocks dMoEs outperform MoEs trained with Tutel by up to 40% | unknown | Tutel 최고 capacity_factor 대비 | 1.4 x speedup |

## 기법

### block-sparse-dropless-moe — 전문가별 토큰 수를 128 의 배수로 올림(round_up)해 블록 대각 희소 위상(topology)을 만들고 블록 희소 GEMM 한 번으로 모든 전문가 처리

- 분류 `sparsity`, 병목 load-imbalance, tensor-core-underuse
- 근거: [megablocks/layers/dmoe.py · topology / indices_and_padded_bins (blocking=128)](https://github.com/databricks/megablocks/blob/952db33d6eac334d22c61e47a0d5d41446298784/megablocks/layers/dmoe.py)
- 근거: [csrc/histogram.h · cub::DeviceHistogram::HistogramEven](https://github.com/databricks/megablocks/blob/952db33d6eac334d22c61e47a0d5d41446298784/csrc/histogram.h)

```
padded_tokens_per_expert = ops.round_up(tokens_per_expert, self.blocking)
block_rows = padded_tokens // self.blocking
```
- 효과: Tutel 대비 최대 40%, dense 대비 최대 2.4x (논문 arxiv 2211.15841)
- 함정: ffn_hidden_size 가 128 의 배수여야
- 학습에 쓰는 법: MoE 에서 토큰 버림·패딩 없이 부하 불균형 흡수.

### fused-moe-grouped-gemm-permute — 정렬된 토큰을 Triton _padded_copy(autotune BLOCK_X 64~256)로 전문가 구간에 모아 grouped GEMM

- 분류 `kernel-fusion`, 병목 memory-roundtrip
- 근거: [megablocks/backend/kernels.py · _padded_copy](https://github.com/databricks/megablocks/blob/952db33d6eac334d22c61e47a0d5d41446298784/megablocks/backend/kernels.py)
- 학습에 쓰는 법: permute/unpermute 를 한 커널로.

## 측정 방법

- ops/*_benchmark.py 로 연산별 시간

## 메모

- 저장소 보관(archived).
