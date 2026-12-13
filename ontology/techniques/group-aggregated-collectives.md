# Batch multiple collectives with ncclGroupStart/End to run at once (amortizing call overhead) (`group-aggregated-collectives`)

- Category: `launch-sync`
- Bottleneck: `latency-bound`, `launch-overhead`
- Repositories: 1

Also known as: Bundle several collectives with ncclGroupStart/End and run them at once (amortizing call overhead)

## Cases

### [NVIDIA/nccl-tests](../../analyses/NVIDIA__nccl-tests.md)

- Evidence: [src/common.cu · agg_iters loop](https://github.com/NVIDIA/nccl-tests/blob/826b3e67e00e479cba37196806a5e310bf1adb20/src/common.cu)
- Use in training: When syncing several small tensors, bundle them into a group to reduce kernel launches and syncs

