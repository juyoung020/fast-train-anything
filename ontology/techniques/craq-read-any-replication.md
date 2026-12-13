# Chain replication (CRAQ): writes head to tail, reads spread over all replicas, scaling read bandwidth with replica count (`craq-read-any-replication`)

- Category: `data-pipeline`
- Bottleneck: `load-imbalance`, `network-bandwidth`
- Repositories: 1

Also known as: Chain replication (CRAQ) — writes go head to tail; reads spread across all replicas in the chain, using read bandwidth times replica count

## Cases

### [deepseek-ai/3FS](../../analyses/deepseek-ai__3FS.md)

- Evidence: [docs/design_notes.md · Data replication](https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/docs/design_notes.md), [src/storage/service/ReliableForwarding.cc · ReliableForwarding](https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/src/storage/service/ReliableForwarding.cc)
- Use in training: For read-heavy workloads (training data, checkpoint loads), place data so all replicas serve reads.
- Pitfalls: If a pending version exists, returns a special status and the client retries or does a relaxed read — no version query to the tail.

