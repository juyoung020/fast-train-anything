# RL weight sync splitting weights into buckets, overlapping H2D, broadcast, and engine reload with double buffering (`bucketed-weight-broadcast-pipeline`)

- Category: `async-pipelining`
- Bottleneck: `communication`, `gpu-idle`, `memory-capacity`, `pcie-transfer`
- Repositories: 2

Also known as: RL weight sync that splits weights into buckets and overlaps H2D, broadcast and engine reload with double buffering / Stream-broadcast training->rollout weight synchronization through 2 fixed-size buckets (overlapping send and receive)

## Cases

### [MoonshotAI/checkpoint-engine](../../analyses/MoonshotAI__checkpoint-engine.md)

- Evidence: [checkpoint_engine/ps.py · ParameterServer._update_per_bucket](https://github.com/MoonshotAI/checkpoint-engine/blob/0ac607299eb711cdd6b164e9eba04a7ade9cf98b/checkpoint_engine/ps.py), [checkpoint_engine/ps.py · ParameterServer._detect_bucket_size](https://github.com/MoonshotAI/checkpoint-engine/blob/0ac607299eb711cdd6b164e9eba04a7ade9cf98b/checkpoint_engine/ps.py)
- Effect: claim: Kimi-K2 1T on thousands of GPUs in about 20 s, under 30 s by the report; source: README.md; conditions: FP8, vLLM
- Use in training: In RL with training and inference on the same GPUs, cuts per-iteration weight update time to a few seconds.
- Pitfalls: If the largest tensor exceeds remaining memory/3, turn off the h2d buffer and fall back to serial mode (_detect_bucket_size)
- Pitfalls: Per-bucket all_reduce(ret_code)+synchronize detects failures early - at the cost of a sync per bucket
- Pitfalls: GPUs must be pinned to NUMA nodes for stable H2D speed

```
buffer = torch.empty(bucket_size * 2, dtype=torch.uint8, device=...)
handle = ipc_handler.export(buffer)         # CUDA IPC shared with the engine
start = gidx % 2 * bucket_size              # double-buffer ping-pong
buffer_b.data.copy_(h2d_buffer[: bucket.size])
dist.broadcast(buffer_b, src=receiver_rank, group=ranks_group)
socket.send_pyobj(_to_named_tensor(bucket.items, gidx % 2 * bucket_size))
```

### [verl-project/verl](../../analyses/verl-project__verl.md)

- Evidence: [verl/checkpoint_engine/nccl_checkpoint_engine.py · NCCLCheckpointEngine](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/checkpoint_engine/nccl_checkpoint_engine.py), [verl/checkpoint_engine/README.md · Supported Backends](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/checkpoint_engine/README.md)
- Use in training: In disaggregated (training and rollout on different GPUs) asynchronous RL, synchronize without a full weight copy every step
- Pitfalls: Tensor metadata goes over a zmq side channel and only the payload over NCCL
- Pitfalls: sharded_nixl has each training rank WRITE only its own shard directly to the rollout TP/EP owners (no training-side all-gather), with the bucket layout computed once and cached

```
bucket_size (int): Bucket size in bytes to transfer multiple weights at one time. Note that we use
    two buffer to send and recv weights at same time, so the device memory overhead is 2 * bucket_size.
self.send_buf = torch.zeros(self.bucket_size, dtype=torch.uint8, device="cuda")
self.recv_buf = torch.zeros(self.bucket_size, dtype=torch.uint8, device="cuda")
```

