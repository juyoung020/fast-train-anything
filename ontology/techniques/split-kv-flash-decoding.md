# Split long KV across CTAs producing partial softmax (max, sum), merged at the end (multi-block, flash-decoding) (`split-kv-flash-decoding`)

- Category: `attention-kernels`
- Bottleneck: `latency-bound`, `load-imbalance`, `low-occupancy`, `tail-latency`
- Repositories: 6

Also known as: Binary-search the smallest KV chunk size such that the post-split task count stays under the cap (max_batch_size_if_split) / Choose the number of KV-axis splits with a heuristic targeting 85% SM efficiency, combining partial results via LSE (combine kernel) / Multiple CTAs split a long KV to produce partial softmax (max, sum) and merge at the end (multi-block, flash-decoding) / Per-request/per-block tile scheduler for SM balance + split-KV then combine / Put the decode attention split count on the CTA grid z axis (split_cnt*head CTAs) and merge with a reduce kernel / Triton split-K decoding attention + partial result merge (merge_attentions)

## Cases

### [Dao-AILab/flash-attention](../../analyses/Dao-AILab__flash-attention.md)

- Evidence: [hopper/heuristics.h · num_splits_heuristic](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/heuristics.h), [hopper/flash_fwd_combine_kernel.h · FlashAttnFwdCombine](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/flash_fwd_combine_kernel.h)
- Use in training: In rollout inference with small batch/head counts (policy decoding), split the KV axis to fill SMs
- Pitfalls: More splits mean more HBM round trips for partial results

```
// batch * n_heads = 48 and 108 SMs: 2 splits (efficiency = 0.89) better than 3 (0.67)
// find the best efficiency, then the smallest number of splits that gets 85% of the best
if (total_mblocks >= 0.8f * num_SMs) { ... split only if one KV head > L2(50MB) ... }
if (num_n_blocks <= 4) { return 1; }
```

### [InternLM/lmdeploy](../../analyses/InternLM__lmdeploy.md)

- Evidence: [src/turbomind/kernels/attention/cta_map.h · AttentionCtaMap (split_cnt_)](https://github.com/InternLM/lmdeploy/blob/3ce1cb114fb24ba0c591fc8264f6d3e66c50f3f2/src/turbomind/kernels/attention/cta_map.h), [src/turbomind/kernels/attention/reduce.h · invokeReduceV3](https://github.com/InternLM/lmdeploy/blob/3ce1cb114fb24ba0c591fc8264f6d3e66c50f3f2/src/turbomind/kernels/attention/reduce.h)
- Use in training: Fill SMs in small-batch long-context decode

```
return dim3(q_cta_cnt_, batch_size_, split_cnt_ * h_cta_cnt_);
```

### [NVIDIA/TensorRT-LLM](../../analyses/NVIDIA__TensorRT-LLM.md)

- Evidence: [cpp/kernels/xqa/mha_sm90.cu · kernel_mha (isMultiBlockMode, nbSubSeq)](https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/kernels/xqa/mha_sm90.cu)
- Use in training: To fill the SMs in evaluation/rollout with small batches and long context, split along the sequence axis
- Pitfalls: For short sequences the merge cost outweighs the gain, so a minimum tile-count threshold is set (multiBlockMinNbTiles, marked in code as needing tuning)

```
bool const isMultiBlockMode = (maxNbSubSeq > 1 && nbTilesInUse >= multiBlockMinNbTiles);
uint32_t const nbSubSeq = isMultiBlockMode ? mha::min(nbTilesInUse / multiBlockMinNbTilesPerCta, maxNbSubSeq) : 1;
```

### [deepseek-ai/FlashMLA](../../analyses/deepseek-ai__FlashMLA.md)

- Evidence: [docs/20250422-new-kernel-deep-dive.md · Tile Scheduler](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/docs/20250422-new-kernel-deep-dive.md)
- Use in training: Balance per-SM work across batches of requests with different lengths

### [facebookresearch/xformers](../../analyses/facebookresearch__xformers.md)

- Evidence: [xformers/ops/fmha/_triton/splitk_kernels.py · splitK kernel](https://github.com/facebookresearch/xformers/blob/25217ff933c4d6d29dcc4e26d487ab8e1c327fc1/xformers/ops/fmha/_triton/splitk_kernels.py), [xformers/ops/fmha/merge_training.py · merge (training merge)](https://github.com/facebookresearch/xformers/blob/25217ff933c4d6d29dcc4e26d487ab8e1c327fc1/xformers/ops/fmha/merge_training.py)
- Use in training: Split along the KV axis for short-query batches

### [flashinfer-ai/flashinfer](../../analyses/flashinfer-ai__flashinfer.md)

- Evidence: [include/flashinfer/attention/scheduler.cuh · PrefillBinarySearchKVChunkSize / PartitionPagedKVCacheBinarySearchMinNumPagePerBatch](https://github.com/flashinfer-ai/flashinfer/blob/a27e4bdf46a97cbcb71cadc738245ab9041f8166/include/flashinfer/attention/scheduler.cuh)
- Use in training: General recipe for finding a uniform chunk size for uneven-length tasks under a "within grid cap" constraint

```
while (low < high) {
  const int64_t mid = (low + high) / 2;
  for (i < batch_size) new_batch_size += ceil_div(packed_qo_len_arr[i], qo_chunk_size) * ceil_div(max(kv_len_arr[i], 1), mid);
  if (new_batch_size > max_batch_size_if_split) low = mid + 1; else high = mid;
}
```

