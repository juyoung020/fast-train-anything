# Inter-process sync via device-side signals incrementing/busy-waiting symmetric-memory counters instead of IPC events (host barrier at launch) (`device-side-signal-sync`)

- Category: `thread-sync-reduction`
- Bottleneck: `communication`, `host-sync`, `launch-overhead`
- Repositories: 1

Also known as: Inter-process sync via device-side signals that increment/busy-wait on symmetric memory counters instead of IPC events (host barrier at launch)

## Cases

### [facebookresearch/xformers](../../analyses/facebookresearch__xformers.md)

- Evidence: [xformers/ops/sequence_parallel_fused_ops.py · _FusedSequenceParallel (docstring, symm_mem.put_signal / wait_signal / memset32)](https://github.com/facebookresearch/xformers/blob/25217ff933c4d6d29dcc4e26d487ab8e1c327fc1/xformers/ops/sequence_parallel_fused_ops.py)
- Use in training: In multi-GPU training, move communication sync onto the device so launches stay asynchronous
- Pitfalls: Run wait kernels on a separate high-priority stream (priority=-1) so they do not block the compute stream
- Pitfalls: A busy-wait kernel occupies one SM — timeout required

```
# IPC events require signaling between processes at launch time ...
# This signaling means that _launching_ our fused operation becomes a synchronization barrier
with torch.cuda.stream(self.memcpy_wait_stream):
    symm_mem.wait_signal(dst_rank, OP_FINISHED_CHANNEL, timeout_ms=...)
with torch.cuda.stream(self.memcpy_stream):
    for bs, si in zip(buffers[dst_rank], scattered_inputs): bs[self.my_rank].copy_(si)
```

