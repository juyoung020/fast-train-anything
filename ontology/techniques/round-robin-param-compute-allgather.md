# Layer-wise distributed optimizer: layers split across DP ranks, full-matrix update, then all_gatherv (`round-robin-param-compute-allgather`)

- Category: `parallelism-data`
- Bottleneck: `communication`, `compute-bound`, `optimizer-state-memory`
- Repositories: 2

Also known as: Layer-wise distributed optimizer - assign layers to DP ranks, update with the full matrix, then all_gatherv / Round-robin per-matrix update computation across ranks then all_gather

## Cases

### [KellerJordan/Muon](../../analyses/KellerJordan__Muon.md)

- Evidence: [muon.py · Muon.step](https://github.com/KellerJordan/Muon/blob/f98f1cacc0263b04290753e32be8d498c1efc806/muon.py)
- Use in training: Cut optimizer time for whole-matrix updates like orthogonalization by having N GPUs each compute 1/N.
- Pitfalls: sorting by size matches all_gather tensor sizes within a round — without it, load imbalance and shape mismatch
- Pitfalls: fills zeros even when grad is None to keep collective order (skipping deadlocks)
- Pitfalls: assumes all ranks already hold the same averaged gradient (after DDP all-reduce)

```
params = sorted(params, key=lambda x: x.size(), reverse=True)
params_pad = params + [torch.empty_like(params[-1])] * (ws - len(params) % ws)
for base_i in range(len(params))[::ws]:
    if base_i + rank < len(params): ... p.add_(update, alpha=-lr)
    dist.all_gather(params_pad[base_i:base_i + ws], params_pad[base_i + rank])
```

### [NVIDIA-NeMo/Emerging-Optimizers](../../analyses/NVIDIA-NeMo__Emerging-Optimizers.md)

- Evidence: [docs/primer/layerwise-distributed-optimizer.md · Layer-wise sharding](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/docs/primer/layerwise-distributed-optimizer.md)
- Use in training: Split ownership by layer when using Muon/Shampoo with ZeRO.
- Pitfalls: Element-wise ZeRO sharding does not fit optimizers that need the whole matrix (Muon) - layer-wise makes communication size variable (all_gatherv)

