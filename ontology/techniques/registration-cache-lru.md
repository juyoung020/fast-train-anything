# Reuse RDMA memory registrations (pinning, key issue) via interval tree + LRU registration cache (`registration-cache-lru`)

- Category: `memory-layout`
- Bottleneck: `latency-bound`, `pcie-transfer`
- Repositories: 1

Also known as: Reuse RDMA memory registration (pinning, key issuing) with an interval tree + LRU registration cache

## Cases

### [openucx/ucx](../../analyses/openucx__ucx.md)

- Evidence: [src/ucs/memory/rcache.inl · ucs_rcache_region_lru_get / put](https://github.com/openucx/ucx/blob/b8816ba31116e947681a2259fb3398b00e59d4a9/src/ucs/memory/rcache.inl), [src/ucs/memory/rcache.c · ucs_rcache_t](https://github.com/openucx/ucx/blob/b8816ba31116e947681a2259fb3398b00e59d4a9/src/ucs/memory/rcache.c)
- Use in training: Do not do pinned-memory and cudaHostRegister every step - register once and reuse (buffer pool)
- Pitfalls: Invalidating ranges the user freed and reallocated needs a memory-event hook

