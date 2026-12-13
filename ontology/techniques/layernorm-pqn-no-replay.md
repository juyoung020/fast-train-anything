# PQN stabilized by LayerNorm + Q(λ) + many parallel envs, no replay buffer or target network (`layernorm-pqn-no-replay`)

- Category: `algo-selection`
- Bottleneck: `memory-capacity`, `sample-efficiency`
- Repositories: 1

Also known as: PQN stabilized with LayerNorm + Q(lambda) + many parallel envs, with no replay buffer or target network

## Cases

### [vwxyzjn/cleanrl](../../analyses/vwxyzjn__cleanrl.md)

- Evidence: [cleanrl/pqn.py · QNetwork (nn.LayerNorm), Q(lambda) targets (q_lambda=0.65)](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/pqn.py)
- Use in training: A DQN family that removes replay-buffer memory and sampling cost on vectorized GPU envs and trains in batches like on-policy

```
+ args.gamma * (args.q_lambda * returns[t + 1] + (1 - args.q_lambda) * next_value) * nextnonterminal
```

