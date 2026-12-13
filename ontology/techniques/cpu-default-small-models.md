# Default device CPU since small models run fastest there (switch with NNODELY_DEVICE=gpu) (`cpu-default-small-models`)

- Category: `algo-selection`
- Bottleneck: `launch-overhead`, `pcie-transfer`
- Repositories: 1

Also known as: Default the device to CPU because small models are fastest on the CPU (switch with NNODELY_DEVICE=gpu)

## Cases

### [tonegas/nnodely](../../analyses/tonegas__nnodely.md)

- Evidence: [README.md · nnodely computes on the CPU, where its small models run fastest](https://github.com/tonegas/nnodely/blob/9237c71efdb09b38e86632056ea9438960437519/README.md)
- Use in training: For models with thousands of parameters and small-batch training, GPU kernel-launch and transfer overhead dominates, so choose after measuring against the CPU.
- Pitfalls: No numerical basis in the repo

