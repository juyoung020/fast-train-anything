# Split spatial axes S and reduction axes R in multiple levels like "SSSRRSRS" mapped to block, vthread, thread, register (`multi-level-tiling-sketch`)

- Category: `cache-blocking`
- Bottleneck: `cache-miss`, `memory-bandwidth`, `register-pressure`
- Repositories: 1

Also known as: Split spatial axes S and reduction axes R into multi-level "SSSRRSRS" tiles mapped to block, vthread, thread, register; insert shared-memory cache_read at a chosen level for cooperative loads

## Cases

### [apache/tvm](../../analyses/apache__tvm.md)

- Evidence: [src/s_tir/meta_schedule/schedule_rule/multi_level_tiling.cc · MultiLevelTilingObj::AddReadReuse / AddWriteReuse / TileLoopNest](https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/src/s_tir/meta_schedule/schedule_rule/multi_level_tiling.cc)
- Use in training: Use as a design template for loop structure of hand-written GEMM/conv kernels (block -> thread -> register tiles, shared-memory loads inside the K loop)
- Pitfalls: max_innermost_factor caps the innermost split size (prevents register blowup); vector_load_lens keeps only valid ones

```
// Do cache_read
SBlockRV cache_read_block = sch->CacheRead(block_rv, i, config.scope, {block_rv});
// Insert cache_read block to the proper place
sch->ComputeAt(cache_read_block, loop_rv, true);
sch->Fuse(ffi::Array<LoopRV>{tensor_loops.end() - tensor_ndim, tensor_loops.end()});
AnnotateCooperativeFetching(&sch, cache_read_block);
```

