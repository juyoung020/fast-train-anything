# Represent variable-length combinatorial problems as max-size fixed arrays + boolean action masks (.at[].set updates) (`static-shape-action-mask`)

- Category: `divergence`
- Bottleneck: `branch-divergence`, `recompilation`
- Repositories: 1

Also known as: Represent variable-length combinatorial problems as max-size fixed arrays + boolean action mask (.at[].set updates)

## Cases

### [instadeepai/jumanji](../../analyses/instadeepai__jumanji.md)

- Evidence: [jumanji/environments/routing/tsp/env.py · TSP._update_state (visited_mask.at[action].set(True)), observe (action_mask=~state.visited_mask)](https://github.com/instadeepai/jumanji/blob/be60de60db789cb708224523ced5271294584a6a/jumanji/environments/routing/tsp/env.py)
- Use in training: For envs with varying entity/candidate counts, keep static shapes with max-size buffers + validity masks to eliminate jit recompiles and branching

```
visited_mask=state.visited_mask.at[action].set(True),
trajectory=state.trajectory.at[state.num_visited].set(action),
action_mask=~state.visited_mask,
```

