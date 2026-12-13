# Subprocess vector env: observations written directly to shared memory; pipes carry only scalars (reward, cost, done) (`async-subprocess-vecenv-shared-memory`)

- Category: `env-vectorization`
- Bottleneck: `python-overhead`, `serialization`, `wallclock-eval-cost`
- Repositories: 3

Also known as: AsyncVectorEnv - workers write observations directly into a shared-memory buffer / Multi-process parallel envs with SubprocVecEnv / Subprocess vector environment where observations are written directly to shared memory and only scalars (reward, cost, termination) go through pipes

## Cases

### [Farama-Foundation/Gymnasium](../../analyses/Farama-Foundation__Gymnasium.md)

- Evidence: [gymnasium/vector/async_vector_env.py · AsyncVectorEnv.__init__](https://github.com/Farama-Foundation/Gymnasium/blob/87e6a07ddda432501f58c50c830cd0c6bb68f19b/gymnasium/vector/async_vector_env.py), [gymnasium/vector/utils/shared_memory.py · create_shared_memory / write_to_shared_memory](https://github.com/Farama-Foundation/Gymnasium/blob/87e6a07ddda432501f58c50c830cd0c6bb68f19b/gymnasium/vector/utils/shared_memory.py)
- Use in training: For multiprocess CPU envs, receive observations through shared memory instead of pipe serialization.
- Pitfalls: with copy=False the returned observation is overwritten on the next step
- Pitfalls: custom spaces don't support shared memory - falls back to shared_memory=False (slow)

```
if self.shared_memory:
    _obs_buffer = create_shared_memory(self.single_observation_space, n=self.num_envs, ctx=ctx)
    self.observations = read_from_shared_memory(self.single_observation_space, _obs_buffer, n=self.num_envs)
```

### [PKU-Alignment/safety-gymnasium](../../analyses/PKU-Alignment__safety-gymnasium.md)

- Evidence: [safety_gymnasium/vector/async_vector_env.py · SafetyAsyncVectorEnv / _worker_shared_memory](https://github.com/PKU-Alignment/safety-gymnasium/blob/ae966e511b9927f06b39c727ca5c650136a4e696/safety_gymnasium/vector/async_vector_env.py)
- Use in training: When running many CPU physics environments in process parallel, pass observation arrays through shared memory without pickling
- Pitfalls: A copy and extension of gymnasium AsyncVectorEnv that returns cost - must track changes in upstream versions

```
write_to_shared_memory(observation_space, index, observation, shared_memory)
pipe.send(((None, reward, cost, terminated, truncated, info), True))
```

### [learnsyslab/safe-control-gym](../../analyses/learnsyslab__safe-control-gym.md)

- Evidence: [safe_control_gym/envs/env_wrappers/vectorized_env/subproc_vec_env.py · SubprocVecEnv](https://github.com/learnsyslab/safe-control-gym/blob/6b5391d014f36fdfa0f9d22d92c77387e5274308/safe_control_gym/envs/env_wrappers/vectorized_env/subproc_vec_env.py)
- Use in training: Split CPU physics envs into as many processes as cores for near-linear throughput scaling.
- Pitfalls: Pipe serialization cost - large observations need shared memory

