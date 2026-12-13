# Measure per-operator max output size with enable_memory_stats, presize via bytes_per_sample_hint (`per-op-buffer-presizing`)

- Category: `memory-layout`
- Bottleneck: `host-sync`
- Repositories: 1

Also known as: Measure per-operator max output size with memory statistics (enable_memory_stats) and presize with bytes_per_sample_hint

## Cases

### [NVIDIA/DALI](../../analyses/NVIDIA__DALI.md)

- Evidence: [docs/advanced_topics_performance_tuning.rst · Operator Buffer Presizing](https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/docs/advanced_topics_performance_tuning.rst)
- Use in training: Preallocate buffers at the max size measured once

