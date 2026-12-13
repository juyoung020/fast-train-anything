# Compare only changed pointers among captured graph kernel-node args, update node params, and replay (no recapture) (`cuda-graph-node-param-patch`)

- Category: `launch-sync`
- Bottleneck: `launch-overhead`, `python-overhead`, `recompilation`
- Repositories: 1

Also known as: Compare only the changed pointers among the kernel-node arguments of the recorded graph, update node parameters and replay (no recapture)

## Cases

### [turboderp-org/exllamav3](../../analyses/turboderp-org__exllamav3.md)

- Evidence: [exllamav3/exllamav3_ext/graph.cu · Graph::record_param, Graph::launch](https://github.com/turboderp-org/exllamav3/blob/896a4f1213ce48138cc5837a6417d41cf5d4bf33/exllamav3/exllamav3_ext/graph.cu)
- Use in training: For step loops where only buffer addresses change (double buffering, etc.), do not re-record the graph - patch only node arguments
- Pitfalls: On ROCm graph-replay gain is at noise level and the 2 MB argument pool per instance grows with every update, so it is off by default (comment)
- Pitfalls: The cuBLAS handle must be created before capture - no allocation during thread-local capture

```
void* p_old_value = kernel_params[param_offset];
if (memcmp(p_old_value, &new_value, param_size)) {
    memcpy(p_old_value, &new_value, param_size);
    node_needs_update[node_idx] = true;
}
```

