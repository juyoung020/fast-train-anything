# BlockLoad/BlockExchange: coalesced striped global reads, smem transpose to blocked per-thread items (`blocked-to-striped-exchange`)

- Category: `memory-layout`
- Bottleneck: `memory-bandwidth`, `uncoalesced-access`
- Repositories: 2

Also known as: BlockLoad/BlockExchange - read global memory striped (coalesced), then convert to a blocked layout of contiguous items per thread via an smem transpose / cub BlockLoad WARP_TRANSPOSE + direct vector IO when lengths match (kDirectIO)

## Cases

### [NVIDIA/cccl](../../analyses/NVIDIA__cccl.md)

- Evidence: [cub/cub/block/block_load.cuh · BLOCK_LOAD_TRANSPOSE / BLOCK_LOAD_WARP_TRANSPOSE / BLOCK_LOAD_VECTORIZE](https://github.com/NVIDIA/cccl/blob/4733e10ff67bb1aaeba9d76646ec21b5cf2a9946/cub/cub/block/block_load.cuh), [cub/cub/block/block_exchange.cuh · BlockExchange::StripedToBlocked](https://github.com/NVIDIA/cccl/blob/4733e10ff67bb1aaeba9d76646ec21b5cf2a9946/cub/cub/block/block_exchange.cuh)
- Use in training: Process several elements per thread (ILP) while keeping global access coalesced
- Pitfalls: The transpose smem avoids bank conflicts with padding/swizzle (handled internally)

### [state-spaces/mamba](../../analyses/state-spaces__mamba.md)

- Evidence: [csrc/selective_scan/selective_scan_fwd_kernel.cuh · Selective_Scan_fwd_kernel_traits (BlockLoadT, kDirectIO, kIsEvenLen)](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/csrc/selective_scan/selective_scan_fwd_kernel.cuh)
- Use in training: A coalesced load followed by a warp transpose for scanning contiguous items per thread (kNItems)

```
static constexpr bool kDirectIO = kIsEvenLen && kNLoads == 1;
using BlockLoadT = cub::BlockLoad<input_t, kNThreads, kNItems, cub::BLOCK_LOAD_WARP_TRANSPOSE>;
```

