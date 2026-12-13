# Heterogeneous task graph handing ops the NPU cannot run to ONNX Runtime CPU (useORT) (`backend-partition-delegation`)

- Category: `algo-selection`
- Bottleneck: `compute-bound`, `developer-time`, `postprocessing-cost`
- Repositories: 3

Also known as: Delegate subgraphs to an accelerator backend via operator-support checks (dtype, constraints), with the rest on portable kernels / Heterogeneous task graph that hands ops the NPU cannot run to ONNX Runtime CPU tasks (useORT) / Specify only the hardware accelerator set (CPU/GPU/NPU); runtime auto-selects delegation and dispatch

## Cases

### [DEEPX-AI/dx_rt](../../analyses/DEEPX-AI__dx_rt.md)

- Evidence: [lib/include/dxrt/inference_option.h · InferenceOption::useORT](https://github.com/DEEPX-AI/dx_rt/blob/9b815efa31c1f81440e7ee3c79ba85a5bd28ca1a/lib/include/dxrt/inference_option.h)
- Use in training: Automatically split NPU-unsupported postprocessing into CPU tasks, but check the CPU share via time breakdown
- Pitfalls: CPU tasks add NPU<->CPU round trips - disabling runs only the NPU part, so postprocessing must be implemented yourself

```
/** if this is true, all task will works. if false, only npu task works. */
bool useORT = ORT_OPTION_DEFAULT;
```

### [google-ai-edge/LiteRT](../../analyses/google-ai-edge__LiteRT.md)

- Evidence: [litert/runtime/compiled_model.cc · LiteRtCompiledModelT::InitializeModel](https://github.com/google-ai-edge/LiteRT/blob/58a20964d84436e3c7ead6a76e9434f6aee44c45/litert/runtime/compiled_model.cc), [litert/runtime/dispatch/dispatch_delegate.cc · dispatch delegate](https://github.com/google-ai-edge/LiteRT/blob/58a20964d84436e3c7ead6a76e9434f6aee44c45/litert/runtime/dispatch/dispatch_delegate.cc)
- Use in training: Deployed policies specify only the accelerator set and leave CPU fallback on failure to the runtime

```
if (hw_accelerators & (kLiteRtHwAcceleratorNpu | kLiteRtHwAcceleratorGpu)) {
  litert::internal::KeepModelBufferReadOnlyUntilWritten(...);
```

### [pytorch/executorch](../../analyses/pytorch__executorch.md)

- Evidence: [backends/xnnpack/partition/xnnpack_partitioner.py · XnnpackOperatorSupport.is_node_supported](https://github.com/pytorch/executorch/blob/5c1e0df609ffae5c6373f5fbbebb28de1ddb6efd/backends/xnnpack/partition/xnnpack_partitioner.py)
- Use in training: Hand over only accelerator-supported ops of the policy graph and count boundaries to check partition quality
- Pitfalls: Backend-switch cost at every subgraph boundary - many small pieces can actually be slower

```
def is_node_supported(self, submodules, node: torch.fx.Node) -> bool:
    ... functions per check_common_constraints(node) / _constraint(target) (mean_dim, maxpool2d_with_indices, quant_per_channel_default ...)
```

