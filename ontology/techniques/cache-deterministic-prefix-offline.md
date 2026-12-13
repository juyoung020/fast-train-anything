# Put a placeholder in the preprocessing pipeline; cache deterministic stages before it offline, run stochastic augmentation after it during training (`cache-deterministic-prefix-offline`)

- Category: `preprocessing-reduction`
- Bottleneck: `dataloader-stall`, `preprocessing-cost`
- Repositories: 1

Also known as: Place a placeholder in the preprocessing pipeline and cache results of earlier (deterministic) stages offline; later (stochastic augmentation) stages run during training

## Cases

### [google/seqio](../../analyses/google__seqio.md)

- Evidence: [README.md · CacheDatasetPlaceholder, use_cached](https://github.com/google/seqio/blob/bfcf0676ed917cdb24dafab0ab8fc9fc4dce4e73/README.md), [seqio/scripts/cache_tasks_main.py · Beam cache job](https://github.com/google/seqio/blob/bfcf0676ed917cdb24dafab0ab8fc9fc4dce4e73/seqio/scripts/cache_tasks_main.py)
- Use in training: Move fixed preprocessing like tokenization out of training

