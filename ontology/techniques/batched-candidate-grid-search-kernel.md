# Evaluate all quantization clipping shrink-ratio candidates in one Triton kernel (`batched-candidate-grid-search-kernel`)

- Category: `kernel-fusion`
- Bottleneck: `launch-overhead`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Evaluate all quantization clipping-shrink-ratio candidates in one Triton kernel - small groups packed several groups per program (packed), large groups split then reduced (split+reduce)

## Cases

### [vllm-project/llm-compressor](../../analyses/vllm-project__llm-compressor.md)

- Evidence: [src/llmcompressor/observers/grid_search.py · _grid_search_observer_triton](https://github.com/vllm-project/llm-compressor/blob/3c8eed95b637159aa93d716eb859b8fb763c95b2/src/llmcompressor/observers/grid_search.py), [src/llmcompressor/observers/mse.py · MemorylessMSEObserver](https://github.com/vllm-project/llm-compressor/blob/3c8eed95b637159aa93d716eb859b8fb763c95b2/src/llmcompressor/observers/mse.py)
- Use in training: Put the candidate axis inside the kernel instead of a Python loop for hyperparameter and scale-candidate evaluation loops
- Pitfalls: The Triton path evaluates the whole grid without patience (early stopping) - a different search count from the eager path

```
if total_values <= tile_values:
    block_values = triton.next_power_of_2(total_values)
    tile_qparams = max(1, tile_values // block_values)
    _grid_search_observer_triton_packed_kernel[(triton.cdiv(num_qparams, tile_qparams),)](...)
else:
    _grid_search_observer_triton_split_kernel[(num_qparams * num_chunks,)](...)
    _grid_search_observer_triton_split_reduce_kernel[(num_qparams,)](...)
```

