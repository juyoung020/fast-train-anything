# Split rays into 256-ray blocks, keep buffers in L1/L2 while a block passes all faces, final propagation right after each 16384 batch (`cache-resident-ray-blocks`)

- Category: `cache-blocking`
- Bottleneck: `cache-miss`, `memory-bandwidth`
- Repositories: 1

Also known as: Split rays into blocks of 256 so buffers stay resident in L1/L2 while a block passes through all surfaces, with the final propagation also done right after 16384-ray groups

## Cases

### [optiland/optiland](../../analyses/optiland__optiland.md)

- Evidence: [optiland/backend/numpy_backend/_trace_kernel.py · _trace_blocks / _propagate_past_last_surface](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/backend/numpy_backend/_trace_kernel.py)
- Use in training: Split the entity batch into cache-sized blocks and process whole steps (several stages) per block - removing per-operator full-array round trips in CPU sims
- Pitfalls: _FINAL_PART must be a multiple of the block size

```
# For each block, each surface runs short loops over the rays of the block ...
# These loops vectorize, and the buffers of a block stay in the L1 or L2 cache
```

