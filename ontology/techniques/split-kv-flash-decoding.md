# 요청·블록 단위 타일 스케줄러로 SM 균형 + split-KV 후 combine (`split-kv-flash-decoding`)

- 분류: `attention-kernels`
- 병목: `latency-bound`, `load-imbalance`, `low-occupancy`, `tail-latency`
- 사용 저장소: 6개

다른 이름: KV 축 분할 수를 SM 효율 85% 기준 휴리스틱으로 고르고 부분 결과를 LSE 로 결합(combine 커널) / Triton split-K 디코딩 어텐션 + 부분 결과 병합(merge_attentions) / 긴 KV 를 여러 CTA 가 나눠 부분 softmax(max, sum)를 만들고 마지막에 병합(멀티블록·flash-decoding) / 디코드 어텐션 split 수를 CTA 격자 z 축(split_cnt*헤드 CTA)에 넣고 reduce 커널로 병합 / 분할 후 작업 수가 상한(max_batch_size_if_split)을 넘지 않는 최소 KV 청크 크기를 이분 탐색 / 요청·블록 단위 타일 스케줄러로 SM 균형 + split-KV 후 combine

## 사례

### [Dao-AILab/flash-attention](../../analyses/Dao-AILab__flash-attention.md)

- 근거: [hopper/heuristics.h · num_splits_heuristic](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/heuristics.h), [hopper/flash_fwd_combine_kernel.h · FlashAttnFwdCombine](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/flash_fwd_combine_kernel.h)
- 학습에 쓰는 법: 배치·헤드 수가 작은 롤아웃 추론(정책 디코딩)에서 KV 축을 쪼개 SM 을 채운다
- 함정: 분할이 많으면 부분 결과 HBM 왕복이 늘어남

```
// batch * n_heads = 48 and 108 SMs: 2 splits (efficiency = 0.89) better than 3 (0.67)
// find the best efficiency, then the smallest number of splits that gets 85% of the best
if (total_mblocks >= 0.8f * num_SMs) { ... split only if one KV head > L2(50MB) ... }
if (num_n_blocks <= 4) { return 1; }
```

### [InternLM/lmdeploy](../../analyses/InternLM__lmdeploy.md)

- 근거: [src/turbomind/kernels/attention/cta_map.h · AttentionCtaMap (split_cnt_)](https://github.com/InternLM/lmdeploy/blob/3ce1cb114fb24ba0c591fc8264f6d3e66c50f3f2/src/turbomind/kernels/attention/cta_map.h), [src/turbomind/kernels/attention/reduce.h · invokeReduceV3](https://github.com/InternLM/lmdeploy/blob/3ce1cb114fb24ba0c591fc8264f6d3e66c50f3f2/src/turbomind/kernels/attention/reduce.h)
- 학습에 쓰는 법: 배치가 작은 긴 문맥 디코드에서 SM 채우기

```
return dim3(q_cta_cnt_, batch_size_, split_cnt_ * h_cta_cnt_);
```

### [NVIDIA/TensorRT-LLM](../../analyses/NVIDIA__TensorRT-LLM.md)

- 근거: [cpp/kernels/xqa/mha_sm90.cu · kernel_mha (isMultiBlockMode, nbSubSeq)](https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/kernels/xqa/mha_sm90.cu)
- 학습에 쓰는 법: 배치가 작고 문맥이 긴 평가·롤아웃에서 SM 을 채우려면 시퀀스 축을 쪼갠다
- 함정: 짧은 시퀀스에서는 병합 비용이 이득보다 커서 최소 타일 수 문턱을 둔다(multiBlockMinNbTiles, 코드에 튜닝 필요 표시)

```
bool const isMultiBlockMode = (maxNbSubSeq > 1 && nbTilesInUse >= multiBlockMinNbTiles);
uint32_t const nbSubSeq = isMultiBlockMode ? mha::min(nbTilesInUse / multiBlockMinNbTilesPerCta, maxNbSubSeq) : 1;
```

### [deepseek-ai/FlashMLA](../../analyses/deepseek-ai__FlashMLA.md)

- 근거: [docs/20250422-new-kernel-deep-dive.md · Tile Scheduler](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/docs/20250422-new-kernel-deep-dive.md)
- 학습에 쓰는 법: 길이가 다른 요청 배치에서 SM 별 작업량 균형

### [facebookresearch/xformers](../../analyses/facebookresearch__xformers.md)

- 근거: [xformers/ops/fmha/_triton/splitk_kernels.py · splitK 커널](https://github.com/facebookresearch/xformers/blob/25217ff933c4d6d29dcc4e26d487ab8e1c327fc1/xformers/ops/fmha/_triton/splitk_kernels.py), [xformers/ops/fmha/merge_training.py · merge (학습용 병합)](https://github.com/facebookresearch/xformers/blob/25217ff933c4d6d29dcc4e26d487ab8e1c327fc1/xformers/ops/fmha/merge_training.py)
- 학습에 쓰는 법: 짧은 쿼리 배치에서 KV 축 분할

### [flashinfer-ai/flashinfer](../../analyses/flashinfer-ai__flashinfer.md)

- 근거: [include/flashinfer/attention/scheduler.cuh · PrefillBinarySearchKVChunkSize / PartitionPagedKVCacheBinarySearchMinNumPagePerBatch](https://github.com/flashinfer-ai/flashinfer/blob/a27e4bdf46a97cbcb71cadc738245ab9041f8166/include/flashinfer/attention/scheduler.cuh)
- 학습에 쓰는 법: 길이가 제각각인 작업을 "그리드 상한 이내" 조건으로 균등 조각 크기를 찾는 일반 요령

```
while (low < high) {
  const int64_t mid = (low + high) / 2;
  for (i < batch_size) new_batch_size += ceil_div(packed_qo_len_arr[i], qo_chunk_size) * ceil_div(max(kv_len_arr[i], 1), mid);
  if (new_batch_size > max_batch_size_if_split) low = mid + 1; else high = mid;
}
```

