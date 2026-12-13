# Speculative execution enabled only when profitable (MTP draft + cost-benefit gate) (`gated-speculation`)

- Category: `speculative-decoding`
- Bottleneck: `iteration-count`
- Repositories: 1

## Cases

### [JustVugg/colibri](../../analyses/JustVugg__colibri.md)

- Evidence: [README.md · Speculation that earns its keep](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/README.md)
- Effect: claim: Qwen3.6 CUDA 99.7–104.5 → 115.8–120.1 tok/s, identical output; source: README.md; conditions: RTX PRO 4000 etc.
- Use in training: inferred: in training loops too, result-identical speculative execution (e.g. precomputing the next rollout) should be enabled only conditionally after measuring cost-benefit.
- Pitfalls: off when draft cost is higher, as with DeepSeek V4

