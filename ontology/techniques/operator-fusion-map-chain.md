# Fuse consecutive compatible map operators into one task, removing intermediate block serialization and object store round trips (`operator-fusion-map-chain`)

- Category: `preprocessing-reduction`
- Bottleneck: `memory-roundtrip`, `preprocessing-cost`, `serialization`
- Repositories: 1

Also known as: Fuse consecutive compatible map operators into one task to remove intermediate block serialization and object-store round trips

## Cases

### [ray-project/ray](../../analyses/ray-project__ray.md)

- Evidence: [python/ray/data/_internal/logical/rules/operator_fusion.py · FuseOperators.apply / _fuse_map_operators_in_dag](https://github.com/ray-project/ray/blob/d5ddf42d2454b176738348b1df578e07b4a57979/python/ray/data/_internal/logical/rules/operator_fusion.py)
- Use in training: Merge several preprocessing stages into one function so inter-process serialization happens once
- Pitfalls: Map fusion loses batch_size information, so repartition fusion must be done first (code TODO)
- Pitfalls: Fusion is impossible if resource requirements (GPU, actor) or concurrency settings differ

```
# Do DFS fusion on compatible pairwise operators in two passes.
# In the first pass, only fuse back-to-back map operators together.
fused_dag = self._fuse_map_operators_in_dag(fused_dag)
```

