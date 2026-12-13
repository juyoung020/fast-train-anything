# Pack many tensor addresses/sizes into a kernel-arg struct (max 110/64/48/36/30 per depth) to apply the optimizer to all tensors in one launch (`multi-tensor-apply`)

- Category: `launch-sync`
- Bottleneck: `launch-overhead`
- Repositories: 1

Also known as: Pack many tensor addresses/sizes into a kernel-argument struct (max 110/64/48/36/30 per depth) and apply the optimizer to all tensors in one launch

## Cases

### [deepspeedai/DeepSpeed](../../analyses/deepspeedai__DeepSpeed.md)

- Evidence: [csrc/adam/multi_tensor_apply.cuh · TensorListMetadata / depth_to_max_tensors / multi_tensor_apply_kernel](https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/csrc/adam/multi_tensor_apply.cuh)
- Use in training: For models with hundreds of parameter tensors, use multi-tensor launches for the optimizer instead of per-tensor kernels.
- Pitfalls: The 4KB kernel-argument limit caps tensors per depth; beyond that, multiple launches.

```
constexpr int depth_to_max_tensors[5] = {110, 64, 48, 36, 30};
constexpr int depth_to_max_blocks[5] = {320, 320, 320, 320, 320};
... unsigned char block_to_tensor[depth_to_max_blocks[n - 1]];
```

