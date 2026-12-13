# Pass layer k's gradient reduce-scatter through the scan carry to overlap with layer k-1 recompute + VJP (peak 4 layers) (`deferred-grad-reduce-scatter`)

- Category: `communication-overlap`
- Bottleneck: `communication`
- Repositories: 1

Also known as: Pass layer k's gradient reduce-scatter through the scan carry to overlap with layer k-1 recomputation + VJP (peak 4 layers)

## Cases

### [ref/google](../../analyses/ref__google.md)

- Evidence: [https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/docs/guides/optimization/fsdp_prefetch.md · prefetch_fsdp_defer_grad_reduce_scatter](https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/docs/guides/optimization/fsdp_prefetch.md)
- Use in training: Hide backward communication

