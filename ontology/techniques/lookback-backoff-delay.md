# Fixed/exponential/jitter __nanosleep backoff when spinning on predecessor tiles, per-architecture tuned constants (`lookback-backoff-delay`)

- Category: `thread-sync-reduction`
- Bottleneck: `lock-contention`, `memory-bandwidth`
- Repositories: 1

Also known as: Fixed/exponential/jittered backoff __nanosleep in the predecessor-wait spin - per-architecture tuning constants

## Cases

### [NVIDIA/cccl](../../analyses/NVIDIA__cccl.md)

- Evidence: [cub/cub/agent/single_pass_scan_operators.cuh · fixed_delay_constructor_t / exponential_backoff_jitter_window_constructor_t](https://github.com/NVIDIA/cccl/blob/4733e10ff67bb1aaeba9d76646ec21b5cf2a9946/cub/cub/agent/single_pass_scan_operators.cuh), [cub/cub/device/dispatch/tuning/tuning_scan.cuh · delay_constructor = fixed_delay_constructor_t<628, 520>](https://github.com/NVIDIA/cccl/blob/4733e10ff67bb1aaeba9d76646ec21b5cf2a9946/cub/cub/device/dispatch/tuning/tuning_scan.cuh)
- Use in training: Spin waits on the GPU (flag polling) use nanosleep backoff to avoid flooding the memory system
- Pitfalls: Below SM70 there is no nanosleep, so __threadfence_block only prevents hoisting

```
NV_IF_TARGET(NV_PROVIDES_SM_70, (::__nanosleep(Delay);));
using delay_constructor = fixed_delay_constructor_t<628, 520>;   // tuned per type and architecture
```

