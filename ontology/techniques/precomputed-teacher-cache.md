# Compute target (teacher) hidden states/outputs for draft (student) training offline once, store as shards + index (mmap): no teacher forward in the training step (`precomputed-teacher-cache`)

- Category: `preprocessing-reduction`
- Bottleneck: `compute-bound`, `preprocessing-cost`
- Repositories: 1

Also known as: Compute target (teacher) hidden states/outputs needed for draft (student) training once offline and store as shards + index (mmap) — removes teacher forward from training steps

## Cases

### [deepseek-ai/DeepSpec](../../analyses/deepseek-ai__DeepSpec.md)

- Evidence: [deepspec/data/target_cache_dataset.py · pack_index_record, validate_target_cache_manifest](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/data/target_cache_dataset.py), [scripts/data/prepare_target_cache.py · prepare_target_cache](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/scripts/data/prepare_target_cache.py)
- Use in training: In distillation/draft training with a frozen teacher, cache teacher outputs.
- Pitfalls: Storage is very large (~38TB).

