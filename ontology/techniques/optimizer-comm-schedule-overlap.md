# Explicitly order per-bank reduce_scatter → update → all_gather inside the optimizer step, interleaving sparse row exchange to overlap communication (`optimizer-comm-schedule-overlap`)

- Category: `communication-overlap`
- Bottleneck: `communication`
- Repositories: 1

Also known as: Explicitly order per-bank reduce_scatter → update → all_gather inside the optimizer step and interleave sparse row exchanges to overlap communication

## Cases

### [KellerJordan/modded-nanogpt](../../analyses/KellerJordan__modded-nanogpt.md)

- Evidence: [track_1_short/optim/anvil.py · SparseUpdate (launch/update/finish), scatter_order, work_order](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/optim/anvil.py), [track_1_short/perf/deferred_gathers.py · deferred gathers](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/deferred_gathers.py)
- Use in training: Distributed Muon/sharded optimizers set communication order explicitly to hide it behind compute.

