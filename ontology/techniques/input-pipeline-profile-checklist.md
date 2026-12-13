# Input bottleneck checklist: non-colocated data IO, expensive online preprocessing (make it one-time offline), metric syncs as hidden barriers blocking prefetch, drop unused features early (`input-pipeline-profile-checklist`)

- Category: `preprocessing-reduction`
- Bottleneck: `dataloader-stall`, `host-sync`, `preprocessing-cost`
- Repositories: 1

Also known as: Input bottleneck checklist; non-colocated data IO, expensive online preprocessing (do once offline), metric syncs as hidden barriers blocking prefetch, drop unused features early

## Cases

### [google-research/tuning_playbook](../../analyses/google-research__tuning_playbook.md)

- Evidence: [README.md · Optimizing the input pipeline](https://github.com/google-research/tuning_playbook/blob/7554a51f5d3002ba90308d39701b586f5a9b962e/README.md)
- Use in training: Check whether per-step device-to-host metric syncs like loss.item() break async prefetch.
- Pitfalls: check with a profiler (Perfetto/TF profiler) first; causes differ per workload

```
Unintentional synchronization barriers that interfere with data pipeline
prefetching. For example, when synchronizing metrics between the device
and host in CommonLoopUtils
```

