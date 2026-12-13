# Stateless Philox uniform RNG taking (seed, offset): regenerate dropout masks in backward instead of storing them (`stateless-philox-rng-recompute`)

- Category: `memory-saving`
- Bottleneck: `activation-memory`, `memory-bandwidth`
- Repositories: 1

Also known as: Replace uniform RNG with stateless Philox taking (seed, offset) so dropout masks are regenerated in backward instead of saved

## Cases

### [Lightning-AI/lightning-thunder](../../analyses/Lightning-AI__lightning-thunder.md)

- Evidence: [thunder/core/rematerialization.py · replace_uniform](https://github.com/Lightning-AI/lightning-thunder/blob/697b83fe17b1843f0136f25a266bf9ebe0b09640/thunder/core/rematerialization.py)
- Use in training: Generate dropout, noise injection, and domain-randomization RNG in the training loop from (seed, step) counters so they are regenerated instead of stored
- Pitfalls: RNG state must be advanced per device manually to match eager random sequences

```
"""For better rematerialization, replace the uniform operator with the stateless uniform_philox operator and manually update the RNG state."""
seed, offset = prims.get_and_update_rng_state(*prev_state[dev], dev)
out = prims.uniform_philox(*bsym.args, **bsym.kwargs, seed=seed, offset=offset)
```

