# Split experiments across the minimum GPU count that avoids KV cache overflow (preemption, re-prefill) and run in parallel (`kv-overflow-aware-gpu-sizing`)

- Category: `scheduling-batching`
- Bottleneck: `kv-cache-memory`, `tail-latency`
- Repositories: 1

Also known as: Split experiments into the minimum GPU count with no KV-cache overflow (preemption, re-prefill) and run them in parallel

## Cases

### [THUDM/slime](../../analyses/THUDM__slime.md)

- Evidence: [docs/en/blogs/release_v0.1.0.md · Doing More Experiments with Fewer GPUs](https://github.com/THUDM/slime/blob/8ec3d9edd9d19ac08e989770dad502f9e3d4db89/docs/en/blogs/release_v0.1.0.md)
- Use in training: Adding GPUs does not change the longest-sample decoding time, so run 2 experiments on 256 GPUs instead of 1 on 512 GPUs
- Pitfalls: If a 64k response is pushed out for 32k tokens it costs a 96k decode - overflow explodes tail latency
- Pitfalls: The training side takes over 18x the parameters in memory -> matched with Megatron CPU Adam

