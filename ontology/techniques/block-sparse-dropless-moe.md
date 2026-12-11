# 전문가별 토큰 수를 128 의 배수로 올림(round_up)해 블록 대각 희소 위상(topology)을 만들고 블록 희소 GEMM 한 번으로 모든 전문가 처리 (`block-sparse-dropless-moe`)

- 분류: `sparsity`
- 병목: `load-imbalance`, `tensor-core-underuse`
- 사용 저장소: 1개

## 사례

### [databricks/megablocks](../../analyses/databricks__megablocks.md)

- 근거: [megablocks/layers/dmoe.py · topology / indices_and_padded_bins (blocking=128)](https://github.com/databricks/megablocks/blob/952db33d6eac334d22c61e47a0d5d41446298784/megablocks/layers/dmoe.py), [csrc/histogram.h · cub::DeviceHistogram::HistogramEven](https://github.com/databricks/megablocks/blob/952db33d6eac334d22c61e47a0d5d41446298784/csrc/histogram.h)
- 효과: claim: Tutel 대비 최대 40%, dense 대비 최대 2.4x; source: README.md; conditions: 논문 arxiv 2211.15841
- 학습에 쓰는 법: MoE 에서 토큰 버림·패딩 없이 부하 불균형 흡수.
- 함정: ffn_hidden_size 가 128 의 배수여야

```
padded_tokens_per_expert = ops.round_up(tokens_per_expert, self.blocking)
block_rows = padded_tokens // self.blocking
```

