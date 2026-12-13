# Ring of 16 page-locked host slots + per-slot events for truly async DMA batch H2D (`pinned-ring-async-h2d`)

- Category: `data-pipeline`
- Bottleneck: `dataloader-stall`, `gpu-idle`, `host-sync`, `pcie-transfer`
- Repositories: 1

Also known as: Ring of 16 page-locked host slots + per-slot events make batch H2D truly async DMA

## Cases

### [KellerJordan/modded-nanogpt](../../analyses/KellerJordan__modded-nanogpt.md)

- Evidence: [track_1_short/perf/pinned_batches.py · PinnedSlot / PINNED_BATCH_SLOTS](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/pinned_batches.py)
- Use in training: When graphs let the host run ahead, any remaining host stall is step time — feed inputs via a pinned ring.
- Pitfalls: non_blocking=True on pageable tensors blocks the host due to driver staging.

