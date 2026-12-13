# Limit the pin-memory copy thread with torch.set_num_threads(1) so it does not hog CPU cores (`pin-memory-single-thread`)

- Category: `thread-sync-reduction`
- Bottleneck: `pcie-transfer`, `thread-oversubscription`
- Repositories: 1

Also known as: The pin-memory copy thread is pinned with torch.set_num_threads(1) so it does not monopolize CPU cores

## Cases

### [meta-pytorch/data](../../analyses/meta-pytorch__data.md)

- Evidence: [torchdata/nodes/pin_memory.py · _pin_memory_loop](https://github.com/meta-pytorch/data/blob/a0266d0646083cad2a2e7ed101f3a0ec4d4c53a9/torchdata/nodes/pin_memory.py)
- Use in training: One pinned-memory staging thread + non_blocking H2D, with helper-thread intra-op thread count of 1

```
# This setting is thread local, and prevents the copy in pin_memory from
# consuming all CPU cores.
torch.set_num_threads(1)
```

