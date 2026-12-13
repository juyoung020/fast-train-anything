# MMapIndexedDataset: .bin tokens + .idx offsets via np.memmap (`pretokenized-memmap-dataset`)

- Category: `preprocessing-reduction`
- Bottleneck: `dataloader-stall`, `preprocessing-cost`
- Repositories: 5

Also known as: Data pipeline combining pre-tokenized numpy files with document concatenation, chunking, and packing instance sources / MMapIndexedDataset — np.memmap of .bin tokens + .idx offsets, scans the file once at startup to warm the page cache (_warmup_mmap_file, skip_warmup option) / Recommends offline preprocessing + Grain worker count tuning, supports Megatron mmap inputs / Tokenize before training into uint16/32 token files, read seq+1 tokens sequentially via memmap; cache dataset blend indices keyed by seed and weights / prepare.py prebuilds train.bin/val.bin (uint16) with GPT-2 BPE; training only takes random-offset slices

## Cases

### [AI-Hypercomputer/maxtext](../../analyses/AI-Hypercomputer__maxtext.md)

- Evidence: [docs/guides/data_input_pipeline/data_pipeline_perf.md · Pre-process offline](https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/docs/guides/data_input_pipeline/data_pipeline_perf.md)
- Use in training: Keep only lightweight preprocessing during training.

### [EleutherAI/gpt-neox](../../analyses/EleutherAI__gpt-neox.md)

- Evidence: [megatron/data/indexed_dataset.py · MMapIndexedDataset / _warmup_mmap_file](https://github.com/EleutherAI/gpt-neox/blob/4b7d32bb7f6b96ce3ff6014b83a174a4448043d4/megatron/data/indexed_dataset.py)
- Use in training: Pay first-disk-access latency before training starts.
- Pitfalls: warmup increases startup time on large data — skip_warmup.

### [allenai/OLMo-core](../../analyses/allenai__OLMo-core.md)

- Evidence: [src/olmo_core/data/numpy_dataset.py · NumpyDatasetBase](https://github.com/allenai/OLMo-core/blob/2510b6347c09f4ee93790427deb6aeadf22566c8/src/olmo_core/data/numpy_dataset.py), [src/olmo_core/data/composable/packing_instance_source.py · packing instance source](https://github.com/allenai/OLMo-core/blob/2510b6347c09f4ee93790427deb6aeadf22566c8/src/olmo_core/data/composable/packing_instance_source.py)
- Use in training: Move tokenization and packing to a pre-training stage.

### [huggingface/nanotron](../../analyses/huggingface__nanotron.md)

- Evidence: [src/nanotron/data/nanoset.py · Nanoset.__getitem__ / build_nanoset_index (cached_data)](https://github.com/huggingface/nanotron/blob/a1d47c7ef0f2442a25871e9d5aa4105313d1c37a/src/nanotron/data/nanoset.py), [src/nanotron/data/tokenized_bytes.py · uses DatatroveFolderDataset](https://github.com/huggingface/nanotron/blob/a1d47c7ef0f2442a25871e9d5aa4105313d1c37a/src/nanotron/data/tokenized_bytes.py)
- Use in training: Removes tokenization/decoding from the training loop, leaving only byte slices — also reduces dataloader worker count.
- Pitfalls: The index cache key must include folders, weights and seed to avoid reusing a wrong cache.

```
dataset = self.dataset_index[idx]
sample_idx = self.dataset_sample_index[idx]
actual_sample = sample_idx % self.dataset_lengths[dataset]
return self.datatrove_datasets[dataset][actual_sample]
```

### [karpathy/nanoGPT](../../analyses/karpathy__nanoGPT.md)

- Evidence: [data/openwebtext/prepare.py · prepare](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/data/openwebtext/prepare.py), [train.py · get_batch (np.memmap uint16)](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py)
- Use in training: Move tokenization out of training time.

