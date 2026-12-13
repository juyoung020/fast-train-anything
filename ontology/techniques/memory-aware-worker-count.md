# Workers = min(cores/2, 6, memory budget / (120 MB + 40 B x file chars)); serial if two do not fit (`memory-aware-worker-count`)

- Category: `thread-sync-reduction`
- Bottleneck: `load-imbalance`, `memory-capacity`, `thread-oversubscription`
- Repositories: 2

Also known as: Choose process count from CPU count, expected memory per worker and a cap, and record the rationale in the manifest / Workers = min(cores/2, 6, memory budget / (120 MB + 40 B x file chars)). Serial if even two do not fit

## Cases

### [CNCKitchen/meshStep](../../analyses/CNCKitchen__meshStep.md)

- Evidence: [src/mesh/pool.ts · defaultThreads (byCores = min(6, hardwareConcurrency/2), byMemory)](https://github.com/CNCKitchen/meshStep/blob/42d112de947e14dbcde1e1e86b66a6fbedb216ad/src/mesh/pool.ts)
- Use in training: Choose parallelism by per-worker memory and serial fraction, not just core count.
- Pitfalls: Little gain beyond 6 (serial-only work dominates, per comment)

### [GH-X-ST/Nausicaa](../../analyses/GH-X-ST__Nausicaa.md)

- Evidence: [03_Control/03_Primitives/dense_archive_runtime.py · worker_count_decision / WorkerCountDecision.as_manifest_fields](https://github.com/GH-X-ST/Nausicaa/blob/78e75e8d1c710569ac5aff081053e34d57f5d45a/03_Control/03_Primitives/dense_archive_runtime.py)
- Use in training: Limit parallel rollout workers by memory budget, not just core count, to avoid swap/OOM, and log the reasoning.

```
if max_workers is not None and candidate > int(max_workers):
    candidate = int(max_workers)
    fallback_reasons.append(f"capped_by_max_workers_{int(max_workers)}")
```

