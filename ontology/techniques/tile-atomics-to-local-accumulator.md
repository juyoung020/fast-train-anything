# Tile write-conflict-resolution (WCR) parallel maps and accumulate per tile in a temp array first to cut global atomics (`tile-atomics-to-local-accumulator`)

- Category: `thread-sync-reduction`
- Bottleneck: `lock-contention`, `memory-bandwidth`
- Repositories: 1

Also known as: Tile write-conflict (WCR) parallel maps and accumulate into per-tile temporary arrays first to reduce the number of global atomic operations

## Cases

### [spcl/dace](../../analyses/spcl__dace.md)

- Evidence: [dace/transformation/auto/auto_optimize.py · tile_wcrs](https://github.com/spcl/dace/blob/d9a2480f10059924f9ae6f48a6ec6b6ff412e131/dace/transformation/auto/auto_optimize.py)
- Use in training: In scatter-add, histograms and embedding-gradient accumulation, accumulate locally and do the atomic only once
- Pitfalls: If the parallel dimension is small, extracting partial parallelism can be worse

```
Tiles parallel write-conflict resolution maps in an SDFG, state,
or subgraphs thereof. Reduces the number of atomic operations by tiling
and introducing transient arrays to accumulate atomics on.
```

