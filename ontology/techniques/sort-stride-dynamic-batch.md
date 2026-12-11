# 청크 안에서 길이로 정렬 후 DP 랭크에 스트라이드 분배, 마이크로배치는 그 안의 최대 길이까지만 패딩 (`sort-stride-dynamic-batch`)

- 분류: `scheduling-batching`
- 병목: `compute-bound`, `load-imbalance`
- 사용 저장소: 1개

## 사례

### [NVIDIA-NeMo/RL](../../analyses/NVIDIA-NeMo__RL.md)

- 근거: [docs/design-docs/sequence-packing-and-dynamic-batching.md · BatchedDataDict.shard_by_batch_size / make_microbatch_iterator_with_dynamic_shapes](https://github.com/NVIDIA-NeMo/RL/blob/8f1d9b8179da91c51474bf3703279e8e7821e5eb/docs/design-docs/sequence-packing-and-dynamic-batching.md)
- 학습에 쓰는 법: 패킹을 못 쓰는 모델에서도 비슷한 길이끼리 묶어 패딩을 줄이고 랭크 간 균형을 맞춘다

```
chunk_idx_indices = sorted(range(batch_size), key=lambda i: chunk_seqlens[i])
# Stride sorted sequences across DP ranks for load balancing
chunk_idx_indices = [chunk_idx_indices[i::shards] for i in range(shards)]
```

