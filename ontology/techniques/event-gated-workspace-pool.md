# Workspace buffer pool per device and dtype; record a CUDA event on release (`event-gated-workspace-pool`)

- Category: `memory-layout`
- Bottleneck: `host-sync`, `lock-contention`, `memory-capacity`
- Repositories: 1

Also known as: Per-device/dtype workspace buffer pool - record a CUDA event on release, other streams wait_event before reuse (record_stream only extends lifetime)

## Cases

### [ModelCloud/GPTQModel](../../analyses/ModelCloud__GPTQModel.md)

- Evidence: [gptqmodel/quantization/gptq.py · _lease_workspace](https://github.com/ModelCloud/GPTQModel/blob/1165802e35751d3914929233385057207e74079a/gptqmodel/quantization/gptq.py)
- Use in training: When several streams/threads recycle large temp buffers, reuse them through an event-based pool instead of allocating, with no extra synchronization
- Pitfalls: Per-device lock held briefly (slot pick and release only), compute runs outside the lock
- Pitfalls: torch.cuda.empty_cache does not free buffers held by the pool - separate release_workspace_cache

```
torch.cuda.current_stream(device).wait_event(slot.ready_event)
# ``record_stream`` only extends allocator lifetime.  The event
# below is the ordering primitive used for cross-stream reuse.
slot.ready_event = torch.cuda.Event(blocking=False, interprocess=False)
slot.ready_event.record(stream)
```

