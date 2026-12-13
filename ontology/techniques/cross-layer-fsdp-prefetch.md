# Turn scan into a custom_vjp pipeline that all-gathers W(k+1) during layer k compute (`cross-layer-fsdp-prefetch`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `gpu-idle`, `latency-bound`
- Repositories: 3

Also known as: Issue the next layer's FSDP all-gather ahead of time during the current layer's compute / Replace scan with a custom_vjp pipeline - all-gather W(k+1) while computing layer k, double buffering with unroll=2+optimization_barrier, all_gather(to="reduced") / Replace the scan layer loop with a jax.custom_vjp pipeline - forward overlaps W(k+1) all-gather with layer k compute, backward overlaps W(k-1) all-gather with layer k recompute+vjp, optionally deferring dW(k+1) reduce-scatter for overlap

## Cases

### [AI-Hypercomputer/maxtext](../../analyses/AI-Hypercomputer__maxtext.md)

- Evidence: [docs/guides/optimization/fsdp_prefetch.md · prefetch_fsdp_weights / prefetch_fsdp_defer_grad_reduce_scatter](https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/docs/guides/optimization/fsdp_prefetch.md), [src/maxtext/layers/fsdp_prefetch.py · FSDP prefetch custom_vjp pipeline](https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/src/maxtext/layers/fsdp_prefetch.py)
- Use in training: Don't trust the compiler's automatic schedule; explicitly prefetch the next layer's communication at layer boundaries.
- Pitfalls: The default XLA schedule keeps collectives inside each layer's while body and can expose them on the critical path (docs).

```
Forward:  all-gather W(k+1) ‖ compute layer k
Backward: all-gather W(k−1) ‖ (recompute + vjp of layer k), then reduce-scatter dW(k)
Backward (defer): reduce-scatter dW(k+1) ‖ all-gather W(k−1) ‖ (recompute + vjp of layer k)
```

### [ref/google](../../analyses/ref__google.md)

- Evidence: [https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/docs/guides/optimization/fsdp_prefetch.md · prefetch_fsdp_weights](https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/docs/guides/optimization/fsdp_prefetch.md), [https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/src/maxtext/layers/fsdp_prefetch.py · body optimization_barrier, unroll=2](https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/src/maxtext/layers/fsdp_prefetch.py)
- Use in training: Remove exposed FSDP communication; peak weights 2 layers forward / 3 layers backward

### [verl-project/verl](../../analyses/verl-project__verl.md)

- Evidence: [docs/perf/perf_tuning.rst · Forward prefetch in FSDP training backend](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/docs/perf/perf_tuning.rst)
- Use in training: Hide all-gather latency behind compute in parameter-sharded training
- Pitfalls: Backward prefetch (BACKWARD_POST) can prefetch wrongly in nested modules so it is unsupported

