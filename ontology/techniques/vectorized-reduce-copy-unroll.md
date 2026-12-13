# 128-bit packed volatile loads + warp hunk unrolling: multi-source reduce and multi-destination copy in one loop (`vectorized-reduce-copy-unroll`)

- Category: `memory-layout`
- Bottleneck: `instruction-throughput`, `memory-bandwidth`
- Repositories: 1

Also known as: 128-bit pack volatile loads + warp "hunk" unrolling put multi-source reduction and multi-destination copy in one loop

## Cases

### [NVIDIA/nccl](../../analyses/NVIDIA__nccl.md)

- Evidence: [src/device/common_kernel.h · reduceCopyPacks](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/common_kernel.h), [src/device/op128.h · load128 / store128](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/op128.h)
- Use in training: Write custom reductions that add several buffers (ensemble averaging, multi-GPU replay merge) with 16B packs and warp-contiguous unrolling
- Pitfalls: If not 16B aligned, go through shared memory once (LL128 loadRegsBegin) to load aligned
- Pitfalls: MinSrcs/MaxSrcs are template constants so the source-count branch is removed at compile time

```
constexpr int BytePerHunk = Unroll * WARP_SIZE * BytePerPack;
for (int u = 0; u < Unroll; u++) {
  acc[u] = ld_volatile_global<BytePerPack>(minSrcs[0]);
  minSrcs[0] += WARP_SIZE * BytePerPack;
}
for (s = 1; s < MinSrcs; s++) ... acc[u] = applyReduce(redFn, acc[u], tmp[u]);
```

