# Small messages skip pacing (timing wheel) and congestion control and go directly over a cached QP (`small-message-bypass-path`)

- Category: `scheduling-batching`
- Bottleneck: `latency-bound`
- Repositories: 1

Also known as: Small messages skip the pacing (timing wheel) and congestion-control stages and are sent directly on a cached QP

## Cases

### [uccl-project/uccl](../../analyses/uccl-project__uccl.md)

- Evidence: [collective/rdma/transport_config.h · kBypassTimingWheelThres / kMAXUseCacheQPSize / kMAXConsecutiveSameChoiceBytes](https://github.com/uccl-project/uccl/blob/0f9e06ff3efaaee95a11bf59cd247ccc6288a783/collective/rdma/transport_config.h)
- Use in training: A general principle of splitting latency-type and throughput-type paths by a size threshold

```
// Message size threshold for allowing using cached QP.
static constexpr uint32_t kMAXUseCacheQPSize = 8192;
// Message size threshold for bypassing the timing wheel.
static constexpr uint32_t kBypassTimingWheelThres = 9000;
```

