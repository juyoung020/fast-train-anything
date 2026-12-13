# Choose between whole-iteration (fwd+bwd) graphs and per-layer scoped graphs (TE attn, mlp, moe_router) (`cuda-graph-scope-selection`)

- Category: `launch-sync`
- Bottleneck: `gpu-idle`, `launch-overhead`, `python-overhead`
- Repositories: 1

Also known as: Choose between a whole-iteration (fwd+bwd) graph and per-layer (TE attn, mlp, moe_router) scope graphs - static shapes, 3 warmups, RNG tracker required, incompatible with NaN checks and CPU offloading

## Cases

### [NVIDIA/skills](../../analyses/NVIDIA__skills.md)

- Evidence: [skills/nemo-mbridge-perf-cuda-graphs/SKILL.md · cuda_graph_impl / cuda_graph_scope](https://github.com/NVIDIA/skills/blob/77df7e6e2c3d0183984e589eec71739a415a0f66/skills/nemo-mbridge-perf-cuda-graphs/SKILL.md)
- Use in training: Wrap training steps such as PPO updates in a graph if shapes are static to remove host launch overhead, but keep data-dependent branches and checks outside the graph.
- Pitfalls: full_iteration requires NaN checks to be off
- Pitfalls: When used with expandable_segments, NCCL_GRAPH_REGISTER=0 is needed

