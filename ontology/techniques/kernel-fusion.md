# One kernel for linesearch jv=J@search, quadratic coefficients, and qacc/Ma/Jaref updates; evaluate 3 alphas at once, load lazily only inside needed branches (`kernel-fusion`)

- Category: `kernel-fusion`
- Bottleneck: `launch-overhead`, `memory-roundtrip`, `register-pressure`
- Repositories: 1

Also known as: Fuse linesearch jv=J@search, quadratic coefficients and qacc/Ma/Jaref updates into one kernel, evaluate 3 alphas at once, late-load only inside needed branches

## Cases

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- Evidence: [mujoco_warp/_src/solver.py · design comment (around line 1080) / fuse_jv = m.nv <= 50 and ...](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/solver.py)
- Use in training: Merge iterative solver inner stages to remove global memory round trips
- Pitfalls: failed attempt: caching EFC data in shared-memory tiles had no effect (comment)

```
fuse_jv = m.nv <= 50 and (not m.is_sparse or (cuda and d.nworld >= 4 * sm_count))
jv_stream = None if fuse_jv else side_stream(d.qacc.device)
```

