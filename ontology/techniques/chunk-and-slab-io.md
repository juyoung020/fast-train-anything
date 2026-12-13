# Split large tensors into 512MB chunks for parallel I/O (concurrency 16 per rank), group small tensors into 128MB slabs to cut I/O count (`chunk-and-slab-io`)

- Category: `data-pipeline`
- Bottleneck: `latency-bound`, `postprocessing-cost`
- Repositories: 1

Also known as: Split large tensors into 512MB chunks for parallel I/O (concurrency 16 per rank), bundle small tensors into 128MB slabs to reduce I/O count

## Cases

### [meta-pytorch/torchsnapshot](../../analyses/meta-pytorch__torchsnapshot.md)

- Evidence: [torchsnapshot/knobs.py · _DEFAULT_MAX_CHUNK_SIZE_BYTES / _DEFAULT_SLAB_SIZE_THRESHOLD_BYTES / _DEFAULT_MAX_PER_RANK_IO_CONCURRENCY](https://github.com/meta-pytorch/torchsnapshot/blob/271ba4ee23217ad3a9a3afb67aca073ee2eba26c/torchsnapshot/knobs.py), [torchsnapshot/batcher.py · batch_write_requests](https://github.com/meta-pytorch/torchsnapshot/blob/271ba4ee23217ad3a9a3afb67aca073ee2eba26c/torchsnapshot/batcher.py)
- Use in training: Bundle hundreds of small parameter tensors into one file to cut save latency
- Pitfalls: Slab bundles need contiguous byte ranges (batcher validation)

```
_DEFAULT_MAX_CHUNK_SIZE_BYTES: int = 512 * 1024 * 1024
_DEFAULT_SLAB_SIZE_THRESHOLD_BYTES: int = 128 * 1024 * 1024
_DEFAULT_MAX_PER_RANK_IO_CONCURRENCY: int = 16
```

