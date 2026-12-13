# Put compiled kernels for all autotune configs in one custom call, measure on device at first run and pick; pass sizes for input-output aliased buffers to restore overwrites during measurement (`runtime-autotune-in-custom-call`)

- Category: `autotuning`
- Bottleneck: `correctness-risk`, `recompilation`
- Repositories: 1

Also known as: Put compiled kernels for every autotune config in one custom call, measure on device at first execution to choose; input-output aliased buffers passed with sizes and restored from overwrites during measurement

## Cases

### [jax-ml/jax-triton](../../analyses/jax-ml__jax-triton.md)

- Evidence: [jax_triton/triton_lib.py · triton_kernel_call_lowering (TritonAutotunedKernelCall, input_output_aliases_with_sizes)](https://github.com/jax-ml/jax-triton/blob/7ce90968589e0a6ff0ce1dfe6a760299704cf262/jax_triton/triton_lib.py), [jax_triton/triton_lib.py · TritonFunction.make_configs (prune_configs)](https://github.com/jax-ml/jax-triton/blob/7ce90968589e0a6ff0ce1dfe6a760299704cf262/jax_triton/triton_lib.py)
- Use in training: When adding hand-written Triton kernels to a JAX training step, tune at runtime without jit recompiles; in-place optimizer kernels require alias restoration
- Pitfalls: Configs conflicting with user metaparams are dropped at lowering (Triton errors) — pre_hook unsupported
- Pitfalls: When measuring in-place update kernels, not restoring aliased buffers applies updates multiple times, giving wrong results

```
input_output_aliases_with_sizes = tuple(
    (input_idx, output_idx, aval_size_bytes(ctx.avals_in[input_idx]))
    for input_idx, output_idx in input_output_aliases.items())
kernel_call = triton_kernel_call_lib.TritonAutotunedKernelCall(
    f"{kernel_call_name} ({triton_fn.name}) {named_static_args}",
    [(call, str(config)) for call, config in strict_zip(kernel_calls, configs)],
    input_output_aliases_with_sizes)
```

