# Claim each trace op by executor priority (dedicated kernel executors first, then fusion executors, always-executor last) (`executor-priority-dispatch`)

- Category: `codegen`
- Bottleneck: `developer-time`, `memory-roundtrip`
- Repositories: 1

Also known as: Each trace op is claimed by executors in list priority (dedicated kernel executors first, fusion executors next, an always-available executor last)

## Cases

### [Lightning-AI/lightning-thunder](../../analyses/Lightning-AI__lightning-thunder.md)

- Evidence: [thunder/executors/passes.py · _transform_for_operator_executor_execution / transform_for_execution](https://github.com/Lightning-AI/lightning-thunder/blob/697b83fe17b1843f0136f25a266bf9ebe0b09640/thunder/executors/passes.py)
- Use in training: Hybrid setup with dedicated kernels for attention and LayerNorm, remaining elementwise ops left to a fusion compiler
- Pitfalls: When a dedicated executor takes an op, fusion breaks at that boundary; set priority by measurement

```
# Transforms a trace by determining which execution transforms to call given the list of executors in priority order
#   - for fusion executors, check if the symbol can be fused (done later)
# Step 3 "Always" executors are given the opportunity to execute unclaimed symbols
```

