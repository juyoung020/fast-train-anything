# Build document-to-sample index (build_sample_idx) and dataset blend indices in pybind C++, cache as .npy (`compiled-index-builder`)

- Category: `preprocessing-reduction`
- Bottleneck: `preprocessing-cost`, `python-overhead`
- Repositories: 1

Also known as: Build doc→sample index (build_sample_idx) and dataset blend index in pybind C++, cache results as .npy

## Cases

### [EleutherAI/gpt-neox](../../analyses/EleutherAI__gpt-neox.md)

- Evidence: [megatron/data/helpers.cpp · build_sample_idx_int32 / build_blending_indices](https://github.com/EleutherAI/gpt-neox/blob/4b7d32bb7f6b96ce3ff6014b83a174a4448043d4/megatron/data/helpers.cpp)
- Use in training: Big Python loops such as building billion-token indexes go to a C++ extension + disk cache.
- Pitfalls: needs compilation on first run (compile_helper).

