# vmap the training function itself over a seed (or hyperparameter) axis to run hundreds of trainings on one GPU (`vmap-over-seeds-hparams`)

- Category: `hyperparameter-optimization`
- Bottleneck: `gpu-idle`, `low-occupancy`, `recompilation`, `wallclock-eval-cost`
- Repositories: 2

Also known as: Learning rate, gamma, etc. as pytree_node=True fields with double vmap over seed x hyperparameters / vmap the training function itself over seed (or hyperparameter) axis to run hundreds of trainings on one GPU

## Cases

### [keraJLi/rejax](../../analyses/keraJLi__rejax.md)

- Evidence: [src/rejax/algos/algorithm.py · Algorithm (learning_rate struct.field(pytree_node=True), total_timesteps pytree_node=False)](https://github.com/keraJLi/rejax/blob/d7510951b7a89ca8463cb2a6d18e21750ec454ff/src/rejax/algos/algorithm.py), [examples/evo_hyperopt.py · @partial(jax.vmap, in_axes=(0, None)) @partial(jax.vmap, in_axes=(None, 0))](https://github.com/keraJLi/rejax/blob/d7510951b7a89ca8463cb2a6d18e21750ec454ff/examples/evo_hyperopt.py)
- Use in training: Train an entire evolutionary/random-search HPO population in one jit call
- Pitfalls: Values that set shapes or loop lengths (total_timesteps, buffer size) must be static; changing them recompiles

```
eval_freq: int = struct.field(pytree_node=False, default=4_096)
learning_rate: chex.Scalar = struct.field(pytree_node=True, default=0.0003)
gamma: chex.Scalar = struct.field(pytree_node=True, default=0.99)
```

### [luchris429/purejaxrl](../../analyses/luchris429__purejaxrl.md)

- Evidence: [README.md · Efficiently run tons of seeds in parallel on one GPU](https://github.com/luchris429/purejaxrl/blob/31756b197773a52db763fdbe6d635e4b46522a73/README.md), [purejaxrl/ppo.py · make_train (pure function train(rng))](https://github.com/luchris429/purejaxrl/blob/31756b197773a52db763fdbe6d635e4b46522a73/purejaxrl/ppo.py)
- Effect: claim: over 1000x vs PyTorch when running many agents in parallel; source: README.md; conditions: GPU, many seeds
- Use in training: Run hyperparameter search and seed repeats as one vmapped training instead of sequentially
- Pitfalls: Fills an idle GPU with the seed axis for small models/small env batches — gains shrink for large models

```
rngs = jax.random.split(rng, NUM_SEEDS)
train_vjit = jax.jit(jax.vmap(make_train(config)))
```

