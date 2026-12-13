# Read-once remote/streaming data via ld.global.nc.L1::no_allocate to avoid L1 pollution (`l1-no-allocate-streaming-load`)

- Category: `memory-layout`
- Bottleneck: `cache-miss`, `memory-bandwidth`
- Repositories: 1

Also known as: Load read-once remote/streaming data with ld.global.nc.L1::no_allocate to avoid L1 pollution

## Cases

### [deepseek-ai/DeepEP](../../analyses/deepseek-ai__DeepEP.md)

- Evidence: [deep_ep/include/deep_ep/common/ptx.cuh · ld.L1::no_allocate.L2::cache_hint.global.nc.v4.s32](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/deep_ep/include/deep_ep/common/ptx.cuh)
- Use in training: For read-once bulk loads like replay buffer sampling, use L1 no-allocate + 16B vector loads
- Pitfalls: nc (read-only path) is undefined if the same kernel writes that address — using it on buffers written by other GPUs is deliberate nonstandard use

```
"  @p ld.L1::no_allocate.L2::cache_hint.global.nc.v4.s32 {%0, %1, %2, %3}, [%4], %7;\n\t"
asm volatile("ld.acquire.sys.L1::no_allocate.global.u32 %0, [%1];" ...);
```

