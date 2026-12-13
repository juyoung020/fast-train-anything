# Concatenate variable-length sequences without padding; kernels read bos/eos from cu_seqlens (cumulative boundaries) (`varlen-packed-sequences`)

- Category: `scheduling-batching`
- Bottleneck: `activation-memory`, `compute-bound`, `memory-bandwidth`, `preprocessing-cost`, `wallclock-eval-cost`
- Repositories: 3

Also known as: Concatenate the batch into one flat sequence and pass boundaries via cu_seqlens / Remove padding tokens (unpad) before the FSDP forward and use variable-length attention

## Cases

### [fla-org/flash-linear-attention](../../analyses/fla-org__flash-linear-attention.md)

- Evidence: [fla/ops/utils/index.py · prepare_chunk_indices / prepare_cu_seqlens_from_mask](https://github.com/fla-org/flash-linear-attention/blob/761f54ea5d590c6295c4eed0385bdece666cbf89/fla/ops/utils/index.py), [fla/ops/common/chunk_h.py · IS_VARLEN (bos, eos)](https://github.com/fla-org/flash-linear-attention/blob/761f54ea5d590c6295c4eed0385bdece666cbf89/fla/ops/common/chunk_h.py)
- Use in training: Concatenate episodes of different lengths without padding to remove wasted compute and masking
- Pitfalls: Passing cu_seqlens_cpu for chunk index computation avoids GPU→CPU sync (argument provided)

```
bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
chunk_counts = (prepare_lens(src) + (chunk_size - 1)).div(chunk_size, rounding_mode='floor')
```

### [huggingface/trl](../../analyses/huggingface__trl.md)

- Evidence: [docs/source/reducing_memory_usage.md · Padding-free](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/docs/source/reducing_memory_usage.md)
- Use in training: Unlike packing, removes only padding without truncating samples
- Pitfalls: Temporarily disabled after DPO refactor (warns and falls back to padding)

### [verl-project/verl](../../analyses/verl-project__verl.md)

- Evidence: [docs/perf/perf_tuning.rst · Enable remove padding (sequence packing)](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/docs/perf/perf_tuning.rst)
- Use in training: Saves forward and backward compute in proportion to the padding ratio
- Pitfalls: For unsupported architectures, add a config to tests/models/test_transformer.py and first compare padded/unpadded outputs

