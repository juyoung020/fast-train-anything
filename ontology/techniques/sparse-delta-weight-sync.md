# Send only positions (int32) + values of elements changed since the last sync, with a hash checksum (`sparse-delta-weight-sync`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `network-bandwidth`
- Repositories: 1

Also known as: Send only the positions (int32) + values of elements changed since the previous synchronization, with a hash checksum

## Cases

### [verl-project/verl](../../analyses/verl-project__verl.md)

- Evidence: [verl/checkpoint_engine/delta_sync/encode.py · DeltaFlush / checksum](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/checkpoint_engine/delta_sync/encode.py)
- Use in training: When few elements actually change in a bf16 update, cut weight-transfer volume in proportion to nnz
- Pitfalls: The position blob also stays on the GPU (a host round trip is pure overhead)

```
One layout: a uint8 positions blob (``indices`` encoding -- int32 absolute
positions, 4 bytes / nnz) plus a parameter-dtype values tensor
p = int(torch.hash_tensor(positions).item()) if positions.numel() else 0
```

