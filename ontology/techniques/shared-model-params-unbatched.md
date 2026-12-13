# Store per-env-identical model constants (link, DOF info) once without env axis; batch only under domain randomization (`shared-model-params-unbatched`)

- Category: `memory-layout`
- Bottleneck: `cache-miss`, `memory-bandwidth`
- Repositories: 1

Also known as: Store model constants identical across envs (link/DOF info) once without an env axis; batch only for domain randomization

## Cases

### [Genesis-Embodied-AI/Genesis](../../analyses/Genesis-Embodied-AI__Genesis.md)

- Evidence: [genesis/engine/solvers/rigid/data.py · dofs_info_envs=solver.n_envs_ if options.batch_dofs_info else ()](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/data.py)
- Use in training: Let all envs read the same cache line for non-randomized physics parameters

```
I_la = [i_la, i_b] if qd.static(rigid_config.batch_links_info) else i_la
```

