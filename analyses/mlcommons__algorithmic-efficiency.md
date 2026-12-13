# mlcommons/algorithmic-efficiency (AlgoPerf)

## Overview
A training-algorithm comparison benchmark. It measures "time to a target metric on the same hardware" as a rule to fairly compare optimizers, schedules and self-tuning. Distributed Shampoo (external tuning) and Schedule-Free (self-tuning) won. The value of this repository is the **measurement rules**.

## Techniques
1. **Time-to-target timer (time-to-target-untimed-eval)**
```python
def _get_time_ddp():
    torch.cuda.synchronize(); t = time.time()
    return sync_ddp_time(t, DEVICE)        # align time across ranks
train_state['accumulated_submission_time'] += train_step_end_time - train_state['last_step_end_time']
# every eval_period_time_sec: prepare_for_eval (time included) → evaluation (time excluded)
```
Between stages `_reset_cuda_mem()` (cuBLAS workspace, gc, empty_cache, peak reset).
2. **Performance profile (performance-profile-aggregate)**: per workload time / best time = τ, area under the cumulative distribution ρ(τ). Non-convergence is ∞.
3. **Hidden workload variants (held-out-workload-variants)**: prevents overfit tuning.
4. **Stream prefetch (async-prefetch-overlap)**: PrefetchedWrapper: non_blocking copy on a side stream + wait_stream. Suspected pitfall: no record_stream.

## Use in training
Use these rules as the criteria for training-acceleration experiments: a synchronized clock, evaluation excluded and evaluation preparation included, performance profiles over several environments, hidden variant environments.

## Sources
- https://github.com/mlcommons/algorithmic-efficiency/blob/58491177c1a0cfcf75f6b2331c512a7d6facd842/submission_runner.py
- https://github.com/mlcommons/algorithmic-efficiency/blob/58491177c1a0cfcf75f6b2331c512a7d6facd842/scoring/performance_profile.py
- https://github.com/mlcommons/algorithmic-efficiency/blob/58491177c1a0cfcf75f6b2331c512a7d6facd842/scoring/algoperf_v05/generate_held_out_workloads.py
- https://github.com/mlcommons/algorithmic-efficiency/blob/58491177c1a0cfcf75f6b2331c512a7d6facd842/algoperf/data_utils.py
