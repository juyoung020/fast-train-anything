# Table of communication steps and bytes on the wire per algorithm; pick by network latency/bandwidth (`comm-steps-bytes-table`)

- Category: `algo-selection`
- Bottleneck: `communication`, `latency-bound`
- Repositories: 1

Also known as: Keep 'communication step count' and 'bytes on the wire' as a table per algorithm and choose by network characteristics (latency/bandwidth)

## Cases

### [pytorch/gloo](../../analyses/pytorch__gloo.md)

- Evidence: [docs/algorithms.md · Communication steps / Bytes on the wire](https://github.com/pytorch/gloo/blob/f516f7802acd854a69deea3dd91639709384d890/docs/algorithms.md)
- Use in training: Compare a hand-written communication pattern first by the two metrics, step count and bytes

```
### allreduce_ring           Communication steps: P-1     Bytes on the wire: P*S
### allreduce_ring_chunked   Communication steps: 4*P     Bytes on the wire: 2*S
### allreduce_halving_doubling  Communication steps: 2*lg(P)  Bytes on the wire: 2*S
```

