# Repeatedly replicate the heaviest logical experts by load stats (minimize max load per replica) to fill physical expert slots (`redundant-expert-replication`)

- Category: `parallelism-model`
- Bottleneck: `load-imbalance`, `straggler`
- Repositories: 1

Also known as: Using load statistics, repeatedly replicate the heaviest logical expert (minimizing max load/replica count) to fill physical expert slots

## Cases

### [deepseek-ai/EPLB](../../analyses/deepseek-ai__EPLB.md)

- Evidence: [eplb.py · replicate_experts](https://github.com/deepseek-ai/EPLB/blob/d52c72d5b2f2fb4c41afbf8eb21366820239913d/eplb.py)
- Use in training: In MoE training and inference, reduce tail latency where the GPU holding a hot expert stalls the whole step. The same replicate+pack structure applies when sharding many objects across GPUs (e.g. sim environment sharding).
- Pitfalls: Load prediction (moving average etc.) is out of scope; if the statistics are wrong, replication is wasted.
- Pitfalls: Replicas use extra weight memory (V3 inference uses about 1-4 per GPU).

```
for i in range(num_log, num_phy):
    redundant_indices = (weight / logcnt).max(dim=-1).indices
    phy2log[:, i] = redundant_indices
    rank[:, i] = logcnt[arangen, redundant_indices]
    logcnt[arangen, redundant_indices] += 1
```

