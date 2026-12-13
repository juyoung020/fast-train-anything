# Double batch size in short runs to find where throughput (examples/s) stops scaling, pick the largest batch that still cuts step count (beyond that, diagnose bottleneck) (`throughput-scaling-batch-size-selection`)

- Category: `scheduling-batching`
- Bottleneck: `communication`, `dataloader-stall`, `gpu-idle`
- Repositories: 1

Also known as: Double the batch size with short runs to find the limit where throughput (examples/s) scales with batch, then pick the largest batch that still reduces step count (beyond that, diagnose bottlenecks)

## Cases

### [google-research/tuning_playbook](../../analyses/google-research__tuning_playbook.md)

- Evidence: [README.md · Determining the feasible batch sizes and estimating training throughput](https://github.com/google-research/tuning_playbook/blob/7554a51f5d3002ba90308d39701b586f5a9b962e/README.md), [README.md · Choosing the batch size to minimize training time](https://github.com/google-research/tuning_playbook/blob/7554a51f5d3002ba90308d39701b586f5a9b962e/README.md)
- Use in training: When choosing env count and rollout length (=batch), the point where SPS stops scaling with batch signals a sync/IO bottleneck; fix the bottleneck there or stop growing the batch.
- Pitfalls: Gradient accumulation gives no throughput gain; explicitly advised against for applied work
- Pitfalls: changing batch requires retuning nearly all optimizer hyperparameters like lr and momentum for a fair comparison
- Pitfalls: beyond the critical batch size step count stops dropping, so larger batches are waste

```
training throughput = (# examples processed per second)
time per step = (batch size) / (training throughput)
When the accelerators aren't yet saturated, if the batch size doubles, the
training throughput should also double ... If this is not the case then the
training pipeline has a bottleneck such as I/O or synchronization
```

