# Split microbatches by token-sum cap rather than sample count and equalize microbatch counts across DP ranks (`token-budget-dynamic-microbatch`)

- Category: `scheduling-batching`
- Bottleneck: `compute-bound`, `load-imbalance`, `memory-capacity`
- Repositories: 1

Also known as: Split micro-batches by a token-sum cap rather than sample count and equalize the micro-batch count across DP ranks

## Cases

### [verl-project/verl](../../analyses/verl-project__verl.md)

- Evidence: [verl/utils/tensor/seqlen_balancing.py · rearrange_micro_batches](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/utils/tensor/seqlen_balancing.py), [docs/perf/perf_tuning.rst · Tuning for Dynamic Batch Size](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/docs/perf/perf_tuning.rst)
- Use in training: In RL batches with large response-length variance, fill the GPU without tuning the micro-batch size
- Pitfalls: ppo_max_token_len_per_gpu must be at least 2x (max prompt + max response)
- Pitfalls: For forward-only (ref, logprob), critic and RM, set the cap to at least 2x the actor's (no vocabulary head or no backward)

```
total_seqlen = seq_len_effective.sum().item()
num_micro_batches = min(num_groups, ceildiv(total_seqlen, max_token_len))
sync_micro_batch_count = dist.is_initialized() and same_micro_num_in_dp and dp_group is not None
```

