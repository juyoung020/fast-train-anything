# Place weights across VRAM/RAM/disk tiers by measured access frequency (LRU + pinned hot set) (`heat-based-tiered-residency`)

- Category: `memory-layout`
- Bottleneck: `memory-capacity`, `pcie-transfer`
- Repositories: 1

Also known as: Place weights in VRAM/RAM/disk tiers by measured usage frequency (LRU + pinned hot set)

## Cases

### [JustVugg/colibri](../../analyses/JustVugg__colibri.md)

- Evidence: [c/cu_tier.h · cut_plan, cut_put, cut_resident, cut_score](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/c/cu_tier.h), [README.md · How it works: A JIT for weights (.coli_usage)](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/README.md)
- Use in training: Split replay buffers, opponent pools and model pools larger than VRAM across GPU/RAM/disk by usage frequency and pin the hot set.
- Pitfalls: don't look only at hit rate: even with lower hit rate, denser GPU compute offsetting more reads can be faster (docs/benchmarking.md)
- Pitfalls: placing by estimated compute balance evicted useful resident weights, -46.2% (failure ledger)

