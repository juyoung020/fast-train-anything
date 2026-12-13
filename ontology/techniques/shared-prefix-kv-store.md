# Offload rollout prefix KV blocks to external shared storage to dedupe across requests/replicas, reset on every weight update (`shared-prefix-kv-store`)

- Category: `kv-cache`
- Bottleneck: `kv-cache-memory`, `load-imbalance`, `tail-latency`
- Repositories: 1

Also known as: Move rollout prefix KV blocks to an external shared store to deduplicate across requests and replicas, reset on every weight update

## Cases

### [verl-project/verl](../../analyses/verl-project__verl.md)

- Evidence: [docs/perf/rollout_kv_offload.md · RL correctness - hard reset on every weight update](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/docs/perf/rollout_kv_offload.md)
- Use in training: Remove re-prefill of rollout.n samples, long system prompts and agent tool history
- Pitfalls: Reusing KV from an old policy contaminates off-policy - clear both local and external KV at the weight-update boundary

