# DataLoaderShard calls next() one batch ahead and sends the current batch to GPU non_blocking, overlapping H2D with reading the next batch (`lookahead-batch-nonblocking-h2d`)

- Category: `data-pipeline`
- Bottleneck: `dataloader-stall`, `gpu-idle`, `pcie-transfer`
- Repositories: 1

## Cases

### [huggingface/accelerate](../../analyses/huggingface__accelerate.md)

- Evidence: [src/accelerate/data_loader.py · DataLoaderShard.__iter__](https://github.com/huggingface/accelerate/blob/bcc1fe6c8a53945effd3987caf6ee2069148ae84/src/accelerate/data_loader.py)
- Use in training: Default that reduces data feed waits in the training loop
- Pitfalls: non_blocking is truly async only with pin_memory=True
- Pitfalls: Reading one batch ahead is originally for 'end detection' (end_of_dataloader); overlap is a side effect

```
current_batch = send_to_device(current_batch, self.device, non_blocking=self._non_blocking)
self._update_state_dict()
next_batch = next(dataloader_iter)
...
yield current_batch
```

