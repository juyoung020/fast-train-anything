# Per-module fast_math, max_unroll and mode (release/debug) options (`fast-math-module-option`)

- Category: `precision`
- Bottleneck: `instruction-throughput`
- Repositories: 1

## Cases

### [NVIDIA/warp](../../analyses/NVIDIA__warp.md)

- Evidence: [warp/_src/context.py · module_options={'fast_math': True}](https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/warp/_src/context.py)
- Use in training: Gain throughput with approximate math functions within the accuracy tolerance
- Pitfalls: fast_math changes accuracy and NaN handling -> a result-changing optimization needs accuracy validation

