# ZeRO-3 records submodule execution order on the first step, then issues parameter all-gathers early (prefetch_bucket_sz) from that trace (`trace-based-param-prefetch`)

- Category: `async-pipelining`
- Bottleneck: `communication`, `memory-capacity`
- Repositories: 1

Also known as: On the first ZeRO-3 step record submodule execution order; later steps use the trace to issue parameter all-gathers ahead (prefetch_bucket_sz) and defer release if within reuse distance

## Cases

### [deepspeedai/DeepSpeed](../../analyses/deepspeedai__DeepSpeed.md)

- Evidence: [deepspeed/runtime/zero/partitioned_param_coordinator.py · PartitionedParameterCoordinator (ZeRoTraceMode RECORD/COMPLETE/INVALID, max_reuse_distance_in_numel, max_available_parameters_in_numel)](https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/deepspeed/runtime/zero/partitioned_param_coordinator.py)
- Use in training: For training steps with fixed execution order, issue communication ahead using the first-step trace.
- Pitfalls: If dynamic control flow changes the order, the trace is invalidated (INVALID) and it slows down without prefetch.

```
# Record trace of the network during a single forward+backward ...
# Use recorded network trace to optimize current forward+backward ...
# Recorded trace does not match current forward+backward or forward pass.
```

