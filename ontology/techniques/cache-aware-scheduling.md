# Sort the queue by longest prefix match (LPM) and DFS weight to maximize cache hits (`cache-aware-scheduling`)

- Category: `scheduling-batching`
- Bottleneck: `algorithmic-complexity`, `kv-cache-memory`
- Repositories: 1

Also known as: Sort the queue by cache-prefix match length (LPM) and DFS weight to maximize cache hits

## Cases

### [sgl-project/sglang](../../analyses/sgl-project__sglang.md)

- Evidence: [python/sglang/srt/managers/schedule_policies/policy.py · SchedulePolicy (LPM, DFS_WEIGHT)](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/srt/managers/schedule_policies/policy.py)
- Use in training: Schedule the n samples of the same prompt back to back so the prefix is reused before eviction
- Pitfalls: Prefix-first breaks fairness (FCFS) and can create tail latency

```
class SchedulePolicy(Enum):
    LPM = "lpm"  # longest prefix match
    DFS_WEIGHT = "dfs-weight"  # depth-first search weighting
```

