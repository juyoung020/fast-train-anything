# Overlap all-gather copies (dedicated memcpy stream) with per-rank matmuls (alternating two compute streams) (`communication-overlap-streams`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `gpu-idle`
- Repositories: 1

Also known as: Overlap all-gather copies (dedicated memcpy stream) with per-rank matmuls (alternating between two compute streams)

## Cases

### [facebookresearch/xformers](../../analyses/facebookresearch__xformers.md)

- Evidence: [xformers/ops/sequence_parallel_fused_ops.py · allgather_and_linear / make_stream_factory](https://github.com/facebookresearch/xformers/blob/25217ff933c4d6d29dcc4e26d487ab8e1c327fc1/xformers/ops/sequence_parallel_fused_ops.py)
- Use in training: Compute on each received shard immediately (per-shard matmul) so the GPU is not idle while waiting on communication

```
self.second_stream = torch.cuda.Stream()
self.memcpy_stream = torch.cuda.Stream(priority=-1)
stream = [current_stream, self.second_stream][self.next_stream_idx]   # alternate matmul across two streams
```

