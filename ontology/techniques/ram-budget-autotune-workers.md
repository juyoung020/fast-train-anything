# Sample a few elements for average size; RAM budget / size sets worker count and prefetch buffer size (`ram-budget-autotune-workers`)

- Category: `autotuning`
- Bottleneck: `dataloader-stall`, `memory-capacity`, `thread-oversubscription`
- Repositories: 1

Also known as: Sample a few elements and auto-set worker count and prefetch buffer size as RAM budget / mean size

## Cases

### [google/grain](../../analyses/google__grain.md)

- Evidence: [grain/_src/python/dataset/transformations/prefetch_autotune.py · _get_num_workers / _get_buffer_size](https://github.com/google/grain/blob/755f33b89d3138132e11642a4a192fbf587c8f08/grain/_src/python/dataset/transformations/prefetch_autotune.py)
- Use in training: Set loader worker count and queue depth from memory budget and measured element size instead of fixed numbers
- Pitfalls: Default sample of 5; data with high size variance risks underestimation

```
average_elem_size_mb = _get_average_element_size_mb([ds], samples_to_check=samples_to_check)
num_workers = int(ram_budget_mb / average_elem_size_mb)
return min(num_workers, max_workers)
```

