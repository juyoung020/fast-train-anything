# Pack each group of 1000 into fixed-length bins with binpacking.to_constant_volume, packing parallelized over worker processes (`offline-sequence-packing`)

- Category: `preprocessing-reduction`
- Bottleneck: `load-imbalance`, `preprocessing-cost`, `straggler`, `tensor-core-underuse`
- Repositories: 3

Also known as: Fill fixed-length bins with binpacking.to_constant_volume for every bundle of 1000, running the packing in parallel with multi-process workers / Pack sequences without padding via trim_and_pack in feature converters / Pack variable-length SFT samples offline up to the max length (micro_batch=1) to eliminate padding compute and processing-time skew across DP ranks

## Cases

### [NVIDIA-NeMo/Megatron-Bridge](../../analyses/NVIDIA-NeMo__Megatron-Bridge.md)

- Evidence: [docs/performance-guide.md · Sequence Packing (enable_offline_packing, packed_sequence_size)](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/2e5d458814049b7b4d9bbd20ec1ce5955d70dda8/docs/performance-guide.md)
- Use in training: Pack batches of uneven-length sequences/episodes to remove padding FLOPs and stragglers together.
- Pitfalls: Document boundaries must be respected with an attention mask (cu_seqlens).

### [google/seqio](../../analyses/google__seqio.md)

- Evidence: [seqio/feature_converters.py · trim_and_pack](https://github.com/google/seqio/blob/bfcf0676ed917cdb24dafab0ab8fc9fc4dce4e73/seqio/feature_converters.py)
- Use in training: Remove padding waste

### [modelscope/ms-swift](../../analyses/modelscope__ms-swift.md)

- Evidence: [swift/dataset/packing.py · calculate_matched_group / _spawn_workers / PACKING_BATCH_SIZE](https://github.com/modelscope/ms-swift/blob/bdc7c9b459593c53995094950520c4f28b10b3d4/swift/dataset/packing.py)
- Use in training: Cut pre-training packing time by the core count and feed the training loop only already-filled fixed-length batches
- Pitfalls: Local packing in units of 1000, so the fill rate is slightly lower than the global optimum (the last incomplete bin is carried to the next bundle)
- Pitfalls: Workers must explicitly choose a multiprocessing context (spawn/fork) to avoid CUDA initialization conflicts

```
def calculate_matched_group(sequences, packing_length: int, is_finished: bool = True, strategy: str = 'binpack'):
    import binpacking
    sequences = binpacking.to_constant_volume(sequences, packing_length, weight_pos=1)
```

