# Sample memcpy bytes to expose hidden data copies as per-line copy volume (MB/s) (`copy-volume-sampling`)

- Category: `diagnose`
- Bottleneck: `memory-bandwidth`, `pcie-transfer`, `serialization`
- Repositories: 1

Also known as: Sample memcpy copied bytes to expose hidden data copies as per-line copy volume (MB/s)

## Cases

### [plasma-umass/scalene](../../analyses/plasma-umass__scalene.md)

- Evidence: [src/include/memcpysampler.hpp · MemcpySampler::memcpy](https://github.com/plasma-umass/scalene/blob/df36d924c9284b9589cc21dd2bb0134d9d110f9d/src/include/memcpysampler.hpp)
- Use in training: Find lines with many numpy<->torch conversions and .cpu() copies and switch to zero-copy or GPU residency
- Pitfalls: The sampling interval is 7x the allocation window (7MB)

