# Run EP dispatch/combine in chunks over a fixed-capacity symmetric buffer (memory independent of worst-case routing imbalance) (`fixed-buffer-chunked-ep`)

- Category: `memory-saving`
- Bottleneck: `load-imbalance`, `memory-capacity`
- Repositories: 1

Also known as: Run EP dispatch/combine in chunks over a fixed-capacity symmetric buffer (memory does not scale with worst-case routing imbalance)

## Cases

### [ByteDance-Seed/Triton-distributed](../../analyses/ByteDance-Seed__Triton-distributed.md)

- Evidence: [docs/flashcomm/index.rst · EPChunkPlanner](https://github.com/ByteDance-Seed/Triton-distributed/blob/5faca681ba50fd6ac5fc7e99db6b885cdd0add2b/docs/flashcomm/index.rst)
- Use in training: Prevents OOM from EP receive buffers exploding due to routing skew early in MoE training.
- Pitfalls: Sync stages grow with chunk count - too small a buffer increases latency

```
planner = EPChunkPlanner(max_num_tokens=8192, chunk_size=1024, num_experts=256, ...)
plan = planner.build(topk_indices, recv_capacity_tokens=fixed_capacity, expert_alignment=128)
for step_layout in ep.prepare_chunk_layouts(topk_indices, offsets, plan):
    recv_step, w_step, step_layout = ep.dispatch(x_bf16, topk_indices, topk_weights, step_layout)
```

