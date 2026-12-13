# PYTORCH_CUDA_ALLOC_CONF=expandable_segments to limit fragmentation in long training runs (`expandable-segments-allocator`)

- Category: `memory-saving`
- Bottleneck: `memory-capacity`
- Repositories: 1

Also known as: PYTORCH_CUDA_ALLOC_CONF=expandable_segments to curb fragmentation in long training

## Cases

### [huggingface/trl](../../analyses/huggingface__trl.md)

- Evidence: [docs/source/reducing_memory_usage.md · PyTorch caching allocator](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/docs/source/reducing_memory_usage.md)
- Use in training: Narrows the allocated vs reserved memory gap in online RL that alternates generation and training
- Pitfalls: vLLM sleep mode reads only PYTORCH_CUDA_ALLOC_CONF, so setting only the new name is not enough

```
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

