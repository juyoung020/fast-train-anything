# Split the model into fragments synced (outer) at different offsets, applied on a separate stream sync_delay steps late to overlap with compute (`streaming-diloco-fragment-sync`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `network-bandwidth`
- Repositories: 1

Also known as: Split the model into fragments, do the outer synchronization at a different offset per fragment, and apply the sync on a separate stream delayed by sync_delay steps to overlap with compute

## Cases

### [meta-pytorch/torchft](../../analyses/meta-pytorch__torchft.md)

- Evidence: [torchft/local_sgd.py · _StreamingDiLoCoFragment (fragment_sync_offset, fragment_sync_delay, fragment_update_alpha, should_quantize, _stream)](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/torchft/local_sgd.py)
- Use in training: On slow inter-node networks (between datacenters), average per fragment every H steps instead of fully synchronous DDP.
- Pitfalls: Stale pseudo-gradients are applied during sync_delay - mixed in with fragment_update_alpha

```
if fragment_sync_offset > sync_every:
    raise ValueError("Fragment must be synced once before `sync_every` steps")
self._stream = torch.cuda.Stream() ...  # Recorded on `_stream` to wait for allreduce to finish
```

