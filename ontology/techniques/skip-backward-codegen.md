# Skip backward kernel generation/compilation with enable_backward=False for kernels not differentiated (`skip-backward-codegen`)

- Category: `jit-compilation`
- Bottleneck: `developer-time`, `recompilation`
- Repositories: 1

Also known as: Skip reverse-kernel generation and compilation for kernels not differentiated with enable_backward=False

## Cases

### [NVIDIA/warp](../../analyses/NVIDIA__warp.md)

- Evidence: [warp/_src/context.py · kernel (enable_backward)](https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/warp/_src/context.py)
- Use in training: RL rollout kernels are forward only - compile time under half (inferred)

