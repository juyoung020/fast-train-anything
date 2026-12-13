# Without minibatches prebuild the whole dataset as one batch reused every epoch (split per rank when distributed) (`full-batch-no-dataloader`)

- Category: `preprocessing-reduction`
- Bottleneck: `dataloader-stall`, `preprocessing-cost`, `python-overhead`
- Repositories: 1

Also known as: With no mini-batching, build the whole data as one batch in advance and reuse it every epoch (split per rank when distributed)

## Cases

### [PINA-org/PINA](../../analyses/PINA-org__PINA.md)

- Evidence: [pina/_src/data/single_batch_data_loader.py · _SingleBatchDataLoader](https://github.com/PINA-org/PINA/blob/cd5143bcc93e36525a7393e7bc64daedcddf8787/pina/_src/data/single_batch_data_loader.py)
- Use in training: Remove DataLoader overhead in small-data and collocation training
- Pitfalls: RuntimeError if the dataset size is smaller than the process count

