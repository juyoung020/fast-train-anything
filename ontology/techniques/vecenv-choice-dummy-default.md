# Default to DummyVecEnv (SubprocVecEnv mostly gives no gain and costs memory), selectable (`vecenv-choice-dummy-default`)

- Category: `env-vectorization`
- Bottleneck: `communication`, `memory-capacity`
- Repositories: 1

Also known as: DummyVecEnv by default (SubprocVecEnv mostly gives no gain and just eats memory), selectable

## Cases

### [DLR-RM/rl-baselines3-zoo](../../analyses/DLR-RM__rl-baselines3-zoo.md)

- Evidence: [rl_zoo3/exp_manager.py · create_envs (make_vec_env vec_env_cls)](https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/rl_zoo3/exp_manager.py)
- Use in training: Light envs use single-process vectorization (no IPC cost); only heavy envs use process parallelism.
- Pitfalls: Subproc pays off only when env steps are heavy (physics/rendering) - choose after measuring

```
# On most env, SubprocVecEnv does not help and is quite memory hungry,
# therefore, we use DummyVecEnv by default
```

