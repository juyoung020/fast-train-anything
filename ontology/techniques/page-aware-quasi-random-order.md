# Quasi-random order sampling within a few buffered data file pages (removes random-access I/O) (`page-aware-quasi-random-order`)

- Category: `data-pipeline`
- Bottleneck: `dataloader-stall`, `memory-capacity`
- Repositories: 1

Also known as: Quasi-random order that keeps only a few data-file pages in a buffer and samples randomly within them (removes random-access I/O)

## Cases

### [libffcv/ffcv](../../analyses/libffcv__ffcv.md)

- Evidence: [ffcv/traversal_order/quasi_random.py · generate_order_inner](https://github.com/libffcv/ffcv/blob/3a12966b3afe3a81733a732e633317d747bfaac7/ffcv/traversal_order/quasi_random.py)
- Use in training: For replay/offline RL datasets larger than memory, read in chunks and shuffle within chunks
- Pitfalls: Distributed mode not implemented (NotImplementedError); buffer is 2*batch_size pages
- Pitfalls: More correlation than full random — a tradeoff when memory is short

```
for page_ix in range(num_pages): random.shuffle(page_to_samples_array[page_ix, :page_size])
page_order = np.random.permutation(num_pages)
while next_page < num_pages and len(current_pages) < buffer_size:
    current_pages.append(page_order[next_page]); next_page += 1
selected_page_ix = np.random.randint(0, len(current_pages))
```

