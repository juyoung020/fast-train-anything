# Fixed-count greedy packing (LPT): sort by weight descending, put into the lightest pack with room; groups to nodes, replicas to GPUs (`greedy-balanced-bin-packing`)

- Category: `problem-structure`
- Bottleneck: `communication`, `load-imbalance`
- Repositories: 1

Also known as: Fixed-count greedy packing (LPT) that sorts by weight descending and puts each item into the lightest pack with free slots, used for group->node and replica->GPU placement

## Cases

### [deepseek-ai/EPLB](../../analyses/deepseek-ai__EPLB.md)

- Evidence: [eplb.py · balanced_packing / rebalance_experts_hierarchical (Step 1~3)](https://github.com/deepseek-ai/EPLB/blob/d52c72d5b2f2fb4c41afbf8eb21366820239913d/eplb.py)
- Use in training: Default solution for distributing pieces of uneven work (experts, env batches, sequences) across devices. Doing it hierarchically (nodes first, then devices) reduces traffic on slow links.
- Pitfalls: Python double loop costs CPU time with many layers and experts (acceptable since rebalancing is infrequent).
- Pitfalls: Hierarchical policy only when num_groups % num_nodes == 0; the goal is keeping same-group experts on one node to cut inter-node traffic.

```
indices = weight.float().sort(-1, descending=True).indices.cpu()
for group in indices[i]:
    pack = min((i for i in range(num_packs) if pack_items[i] < groups_per_pack),
               key=pack_weights.__getitem__)
```

