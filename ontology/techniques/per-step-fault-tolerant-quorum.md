# Reconfigure replica groups each step via quorum (lighthouse heartbeat), quorum computed asynchronously overlapped with forward (`per-step-fault-tolerant-quorum`)

- Category: `multi-device`
- Bottleneck: `gpu-idle`, `host-sync`, `straggler`
- Repositories: 1

Also known as: Change the replica-group composition every step through the quorum (lighthouse heartbeat), with the quorum computation overlapped asynchronously with the forward pass

## Cases

### [meta-pytorch/torchft](../../analyses/meta-pytorch__torchft.md)

- Evidence: [src/lighthouse.rs · Lighthouse quorum](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/src/lighthouse.rs), [torchft/manager.py · Manager.start_quorum / _async_quorum (use_async_quorum=True, ThreadPoolExecutor max_workers=1)](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/torchft/manager.py)
- Use in training: At hundreds of GPUs or more, when one node fails, drop only that group and continue to the next step instead of a full restart (checkpoint load).
- Pitfalls: Fault tolerance only along the replica dimension (the replicate axis of DDP/HSDP); a failure inside the shard axis removes that whole group
- Pitfalls: optimizer.step is applied only if all should_commit votes succeed - a failed step is discarded

```
use_async_quorum: whether to run the quorum asynchronously during the forward pass
self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="async_quorum")
```

