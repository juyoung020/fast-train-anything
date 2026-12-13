# Convergence loops as device-side conditional nodes (`conditional-graph-nodes`)

- Category: `launch-sync`
- Bottleneck: `gpu-idle`, `host-sync`
- Repositories: 1

Also known as: Keep unconverged world count (nsolving) as a device array and loop with wp.capture_while; sleep/wake via capture_if

## Cases

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- Evidence: [mujoco_warp/_src/solver.py · wp.capture_while(nsolving, while_body=_solver_iteration, ...)](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/solver.py), [mujoco_warp/_src/forward.py · wp.capture_if(woke, on_true=sleep.update_sleep, ...)](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/forward.py)
- Use in training: Iterative solver convergence checks inside the GPU, zero host round trips
- Pitfalls: Requires CUDA 12.4+; kernels inside conditional graphs use @cache_kernel to avoid regeneration (crash avoidance)

```
wp.capture_while(nsolving, while_body=_solver_iteration, m=m, d=d, ctx=ctx, nsolving=nsolving)
```

