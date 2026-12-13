# Sync only low-rank matrices instead of the data-parallel gradient all-reduce (PowerSGD family, same result) (`low-rank-compressed-dp-sync`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `network-bandwidth`
- Repositories: 1

Also known as: Synchronize only low-rank matrices instead of the data-parallel gradient all-reduce (PowerSGD family, identical results)

## Cases

### [microsoft/dion](../../analyses/microsoft__dion.md)

- Evidence: [dion/dion.py · Dion](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/dion.py)
- Use in training: In multi-node training with narrow inter-node bandwidth, cut DP communication volume by the rank_fraction ratio.
- Pitfalls: Momentum differs per rank (decoupled momentum) - synchronize_for_checkpoint() is mandatory before a checkpoint
- Pitfalls: Always run backward under no_sync() with DDP

