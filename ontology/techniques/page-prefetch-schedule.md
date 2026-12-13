# Know the epoch order ahead, compute each page's first and last use batch for slot reuse + prefetch 3 batches ahead (`page-prefetch-schedule`)

- Category: `async-pipelining`
- Bottleneck: `dataloader-stall`, `memory-capacity`
- Repositories: 1

Also known as: Know the epoch order in advance, compute each page's first/last use batch for slot reuse + prefetch 3 batches ahead

## Cases

### [libffcv/ffcv](../../analyses/libffcv__ffcv.md)

- Evidence: [ffcv/memory_managers/process_cache/schedule.py · compute_schedule](https://github.com/libffcv/ffcv/blob/3a12966b3afe3a81733a732e633317d747bfaac7/ffcv/memory_managers/process_cache/schedule.py)
- Use in training: For data with known access order (fixed-seed shuffle), use an offline schedule for minimal memory slots + exact prefetch

```
prefetch_start = max(0, page_start[page] - prefetch_ahead)
can_prefetch_at[prefetch_start].add(page)
leaving_at[page_end[page] + 1].add(page)
...
if free_slots: slot = free_slots.pop()
else: slot = next_slot; next_slot += 1
```

