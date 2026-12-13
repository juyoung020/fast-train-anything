# Dump checkpoints to host memory in seconds, then async to HDFS; on recovery one worker per DP group reads and broadcasts (`hostmem-ckpt-then-hdfs-broadcast-restore`)

- Category: `data-pipeline`
- Bottleneck: `host-sync`, `network-bandwidth`
- Repositories: 1

Also known as: Dump the checkpoint to host memory in seconds then asynchronously to HDFS, with recovery where only one worker per DP group reads and broadcasts

## Cases

### [ref/bytedance](../../analyses/ref__bytedance.md)

- Evidence: [https://arxiv.org/abs/2402.15627 · Fault tolerance](https://arxiv.org/abs/2402.15627)
- Effect: claim: Progress recovered within 15 minutes, effective training time over 90%, over 90% of failures handled automatically; source: https://arxiv.org/abs/2402.15627; conditions: Several weeks, 100+ restarts
- Use in training: Goodput of large-scale training.

