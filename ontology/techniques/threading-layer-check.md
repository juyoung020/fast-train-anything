# UserWarning when Numba falls back to the slow workqueue threading layer (no TBB/OpenMP detected); log config at debug (`threading-layer-check`)

- Category: `diagnose`
- Bottleneck: `launch-overhead`
- Repositories: 1

Also known as: UserWarning when Numba falls back to the slow workqueue threading layer (detects no TBB/OpenMP); config logged at debug

## Cases

### [camUrban/PteraSoftware](../../analyses/camUrban__PteraSoftware.md)

- Evidence: [pterasoftware/_aerodynamics_functions.py · report_thread_settings](https://github.com/camUrban/PteraSoftware/blob/1c7b09f84910baf851b4d4d471c71c6f7be6f5e0/pterasoftware/_aerodynamics_functions.py)
- Use in training: Numba/OpenMP-based envs should check and warn about the actual threading backend at startup.
- Pitfalls: Falls back to workqueue if tbb is installed but fails to load

```
That layer charges a large fixed cost to every parallel kernel launch, no matter how
small the launch or how few threads it uses, which slows every simulation.
```

