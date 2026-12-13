# Terminated envs auto-reset inside the worker on the next send (`auto-reset-in-worker`)

- Category: `training-loop`
- Bottleneck: `host-sync`, `python-overhead`
- Repositories: 1

Also known as: Finished environments are reset automatically inside the worker at the next send

## Cases

### [sail-sg/envpool](../../analyses/sail-sg__envpool.md)

- Evidence: [envpool/core/async_envpool.h · worker loop (reset = action->force_reset || env->IsDone())](https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/async_envpool.h)
- Use in training: Remove Python branches for done handling in the training loop and finish resets in the environment layer
- Pitfalls: On the reset step the received action is discarded and the first observation is returned (next-step auto-reset) - the GAE mask must be matched to this

```
bool reset = action->force_reset || env->IsDone();
env->EnvStep(state_buffer_queue_.get(), action->order, reset, action->force_reset);
```

