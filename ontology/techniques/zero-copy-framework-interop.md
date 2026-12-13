# Wrap raw buffers as Arrow arrays zero-copy (Array.from_buffers); sort engine swappable among polars/arrow/duckdb (`zero-copy-framework-interop`)

- Category: `data-pipeline`
- Bottleneck: `memory-roundtrip`, `pcie-transfer`, `preprocessing-cost`, `python-overhead`, `serialization`
- Repositories: 5

Also known as: Connect Warp <-> JAX <-> Torch via DLPack without host round trips / In delegated execution, pass framework tensor pointers to the backend as external values as is and only re-propagate shapes / JAX↔Torch↔NumPy array conversion wrappers (via DLPack) / Lower Triton kernels to XLA FFI custom calls so JAX arrays are passed to kernels without copies (input-output aliasing supported)

## Cases

### [Farama-Foundation/Gymnasium](../../analyses/Farama-Foundation__Gymnasium.md)

- Evidence: [gymnasium/wrappers/vector/jax_to_torch.py · JaxToTorch](https://github.com/Farama-Foundation/Gymnasium/blob/87e6a07ddda432501f58c50c830cd0c6bb68f19b/gymnasium/wrappers/vector/jax_to_torch.py), [gymnasium/wrappers/vector/array_conversion.py · ArrayConversion](https://github.com/Farama-Foundation/Gymnasium/blob/87e6a07ddda432501f58c50c830cd0c6bb68f19b/gymnasium/wrappers/vector/array_conversion.py)
- Use in training: In JAX sim + PyTorch training, pass observations while keeping them on the same GPU.
- Pitfalls: inferred: copies happen across different devices - keep the same device

### [LuoXueling/MechFoundry](../../analyses/LuoXueling__MechFoundry.md)

- Evidence: [src/warp_wrapper/core/jax_amg_solver.py · module docstring (via DLPack ... never stage through host memory)](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/jax_amg_solver.py)
- Use in training: When mixing sim (Warp) and training (Torch/JAX) frameworks, pass tensors via DLPack to stay GPU-resident.
- Pitfalls: Need XLA_PYTHON_CLIENT_PREALLOCATE-style settings so JAX does not preallocate GPU memory (README)

### [deepseek-ai/smallpond](../../analyses/deepseek-ai__smallpond.md)

- Evidence: [benchmarks/gray_sort_benchmark.py · arrow.Array.from_buffers](https://github.com/deepseek-ai/smallpond/blob/52ecc5e45535c7448f848bcb45b0da00d9484f81/benchmarks/gray_sort_benchmark.py)
- Use in training: Eliminate serialization between preprocessing stages by passing column buffers as-is.

### [jax-ml/jax-triton](../../analyses/jax-ml__jax-triton.md)

- Evidence: [jax_triton/triton_lib.py · triton_call / jax.ffi.ffi_lowering(CUSTOM_CALL_TARGET_NAME)](https://github.com/jax-ml/jax-triton/blob/7ce90968589e0a6ff0ce1dfe6a760299704cf262/jax_triton/triton_lib.py)
- Use in training: Keeps the whole step as one execution unit even with custom kernels inside JAX jit
- Pitfalls: Without cost_estimate, the XLA scheduler does not know kernel cost — communication overlap placement may suffer

```
rule = jax.ffi.ffi_lowering(CUSTOM_CALL_TARGET_NAME, api_version=4,
    operand_output_aliases=input_output_aliases, has_side_effect=has_side_effect)
kwargs: dict[str, Any] = {"opaque": zlib.compress(call_proto)}
if cost_estimate is not None:
  kwargs["cost_estimate_json"] = json.dumps(dict(cost_estimate))
```

### [pytorch/executorch](../../analyses/pytorch__executorch.md)

- Evidence: [backends/xnnpack/runtime/XNNExecutor.cpp · XNNExecutor::prepare_args](https://github.com/pytorch/executorch/blob/5c1e0df609ffae5c6373f5fbbebb28de1ddb6efd/backends/xnnpack/runtime/XNNExecutor.cpp)
- Use in training: Pass sim buffers to the inference backend by pointer without copying
- Pitfalls: reshape_runtime on every call - a cost that could be skipped if shapes are fixed (inferred)

```
externals_[i].data = tensor->mutable_data_ptr<float>();
status = xnn_reshape_external_value(runtime_.get(), ext_id, num_dims, dims);
...
status = xnn_reshape_runtime(runtime_.get());   // shape propagation + memory-plan update
```

