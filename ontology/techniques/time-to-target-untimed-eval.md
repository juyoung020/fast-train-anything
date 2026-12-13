# Time-to-target measurement: timestamp after cuda.synchronize each step (DDP syncs time across ranks) (`time-to-target-untimed-eval`)

- Category: `measurement`
- Bottleneck: `measurement-error`, `postprocessing-cost`
- Repositories: 1

Also known as: Time-to-target measurement - cuda.synchronize every step and then take the time (DDP synchronizes time across ranks), evaluation outside the timer every eval_period, prepare_for_eval inside the timer

## Cases

### [mlcommons/algorithmic-efficiency](../../analyses/mlcommons__algorithmic-efficiency.md)

- Evidence: [submission_runner.py · _get_time_ddp](https://github.com/mlcommons/algorithmic-efficiency/blob/58491177c1a0cfcf75f6b2331c512a7d6facd842/submission_runner.py), [submission_runner.py · train_once](https://github.com/mlcommons/algorithmic-efficiency/blob/58491177c1a0cfcf75f6b2331c512a7d6facd842/submission_runner.py)
- Use in training: Report training-speedup claims as 'wall clock to the same target metric', with evaluation and logging separated.
- Pitfalls: Swapping in averaged weights before evaluation (Schedule-Free eval etc.) is counted in time via prepare_for_eval - blocks the trick of making post-processing 'free'
- Pitfalls: _reset_cuda_mem (clearing the cublas workspace, gc, empty_cache) is called between stages to remove memory interference between measurements
- Pitfalls: Synchronizing every step is for measurement accuracy - it costs in real training code

```
def _get_time_ddp():
    torch.cuda.synchronize(); t = time.time()
    return sync_ddp_time(t, DEVICE)
train_state['accumulated_submission_time'] += (train_step_end_time - train_state['last_step_end_time'])
if (train_step_end_time - train_state['last_eval_time']) >= workload.eval_period_time_sec ...:
    optimizer_state, model_params, model_state = prepare_for_eval(...)   # timed
```

