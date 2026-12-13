# Low-rank key-cache compression + value-cache CPU offload + per-step sparse KV selection and on-the-fly restore (`lowrank-key-offload-value-sparse-kv`)

- Category: `kv-cache`
- Bottleneck: `kv-cache-memory`, `memory-capacity`
- Repositories: 1

Also known as: Low-rank key cache compression + CPU offload of value cache + per-step sparse KV selection and on-the-fly reconstruction

## Cases

### [ByteDance-Seed/ShadowKV](../../analyses/ByteDance-Seed__ShadowKV.md)

- Evidence: [https://arxiv.org/abs/2410.21465 · ShadowKV](https://arxiv.org/abs/2410.21465), [README.md · test/eval_acc.py --method shadowkv](https://github.com/ByteDance-Seed/ShadowKV/blob/e51904cdeab7d4d34013370f09f2cf5fcd655e15/README.md)
- Effect: claim: Up to 6x batch, up to 3.04x throughput; source: https://arxiv.org/abs/2410.21465; conditions: A100
- Use in training: Raise generation throughput in RL long rollouts by growing the batch.
- Pitfalls: Value offload depends on PCIe bandwidth - gains shrink as the number of selected KV grows

