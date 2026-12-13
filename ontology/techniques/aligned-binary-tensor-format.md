# Store binary tensor chunks aligned to 64B multiples (tenbin), usable directly via mmap/RDMA without decoding (`aligned-binary-tensor-format`)

- Category: `preprocessing-reduction`
- Bottleneck: `preprocessing-cost`, `serialization`
- Repositories: 1

Also known as: Store as binary tensor chunks (tenbin) aligned to multiples of 64B so they can be used directly by mmap or RDMA without decoding

## Cases

### [webdataset/webdataset](../../analyses/webdataset__webdataset.md)

- Evidence: [src/webdataset/tenbin.py · module docstring (magic, length, bytes multiple of 64)](https://github.com/webdataset/webdataset/blob/e0953f9bba17b416d5792d5a263b171c266e78be/src/webdataset/tenbin.py)
- Use in training: Store observation and action arrays as aligned raw bytes instead of pickle/JSON for zero decoding on load

