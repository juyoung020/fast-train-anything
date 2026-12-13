# Threads that use the data initialize it in parallel (first touch) to place it in NUMA-local memory (`numa-interleave-bandwidth`)

- Category: `cpu-parallel`
- Bottleneck: `memory-bandwidth`
- Repositories: 2

Also known as: Interleave resident weights across NUMA nodes to use both memory controllers / Threads that will use the data initialize it in parallel (first touch) to place it in NUMA-local memory

## Cases

### [JustVugg/colibri](../../analyses/JustVugg__colibri.md)

- Evidence: [docs/experiments/glm52-decode-failure-ledger-2026-07-31.md · Whole-expert NUMA ownership (rejected)](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/docs/experiments/glm52-decode-failure-ledger-2026-07-31.md)
- Effect: claim: interleaved 8.84–8.92 tok/s vs single-node 6.16 tok/s; source: docs/experiments/glm52-decode-failure-ledger-2026-07-31.md; conditions: 6x RTX 5090 dual socket
- Use in training: When running envs and buffers on dual-socket CPUs, interleave large arrays to combine bandwidth.
- Pitfalls: cudaHostAlloc pinned memory breaks NUMA interleave, dropping CPU bandwidth to 38 GB/s

### [jeffhammond/STREAM](../../analyses/jeffhammond__STREAM.md)

- Evidence: [stream.c · #pragma omp parallel for (init loop)](https://github.com/jeffhammond/STREAM/blob/6703f7504a38a8da96b353cadafa64d3c2d7a2d3/stream.c)
- Use in training: On multi-socket servers, have the worker threads that use the rollout buffer initialize it themselves
- Pitfalls: If the main thread initializes alone, all pages land on one socket

