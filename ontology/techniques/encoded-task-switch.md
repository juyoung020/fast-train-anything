# Encode task rules as integer arrays and scan a lax.switch decoder; per-env rules vmap as one program (`encoded-task-switch`)

- Category: `divergence`
- Bottleneck: `branch-divergence`, `recompilation`
- Repositories: 1

Also known as: Task rules as integer-encoded arrays, decoded via lax.switch inside scan — per-env different rules vmap through the same program

## Cases

### [dunnolab/xland-minigrid](../../analyses/dunnolab__xland-minigrid.md)

- Evidence: [src/xminigrid/core/rules.py · check_rule (jax.lax.switch(encoding[0], ...), jax.lax.scan(_check, (grid, agent), encodings))](https://github.com/dunnolab/xland-minigrid/blob/0d306d1414dcb6e451358d94e7d9a91879462ee1/src/xminigrid/core/rules.py)
- Use in training: In meta-RL where tasks/scenarios differ per env, make scenarios data (integer arrays) and keep a single kernel
- Pitfalls: switch under vmap computes all 12 rules then selects — author acknowledges the cost in a comment
- Pitfalls: Empty rules (EmptyRule) used as padding to fix rule count to a static shape

```
# this is very costly, will evaluate all rules under vmap. Submit a PR if you know how to do it better!
grid, agent = jax.lax.switch(encoding[0], (lambda: EmptyRule.decode(encoding)(...), ...))
(grid, agent), _ = jax.lax.scan(_check, (grid, agent), encodings)
```

