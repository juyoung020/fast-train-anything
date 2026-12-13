# Split time ranges into startup (import, build, compile), warm steps, graph replay, render, transfer, and memory (`scoped-timing-profile-first`)

- Category: `measurement`
- Bottleneck: `developer-time`, `measurement-error`
- Repositories: 1

Also known as: Split time scopes into startup (import, build, compile), warm-up steps, graph replay, rendering, transfer and memory; choose changes only after seeing evidence in a profile, one at a time (limited sweep for coupled settings), and estimate variance with before/after repeats

## Cases

### [NVIDIA/skills](../../analyses/NVIDIA__skills.md)

- Evidence: [skills/newton-performance/SKILL.md · ## 4. Measure, change, verify](https://github.com/NVIDIA/skills/blob/77df7e6e2c3d0183984e589eec71739a415a0f66/skills/newton-performance/SKILL.md)
- Use in training: Measure training-throughput improvements per scope first; keep a change only if it passes profile evidence -> single-variable change -> repeated measurement -> accuracy check.
- Pitfalls: Do not claim GPU speedup from CPU measurement or source review

```
Exclude warm-up, compilation, and the first graph launch from steady-state
timing, synchronize at the timing boundaries, and add only the
instrumentation the question needs.
```

