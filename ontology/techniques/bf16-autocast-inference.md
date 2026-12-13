# bf16 autocast inference on CUDA only, explicitly disabled on CPU (`bf16-autocast-inference`)

- Category: `low-precision-training`
- Bottleneck: `compute-bound`, `memory-bandwidth`
- Repositories: 1

Also known as: bf16 autocast inference only on CUDA, explicitly disabled on CPU

## Cases

### [NVIDIA/physicsnemo-cfd](../../analyses/NVIDIA__physicsnemo-cfd.md)

- Evidence: [physicsnemo/cfd/evaluation/models/inference_autocast.py · cuda_bf16_autocast](https://github.com/NVIDIA/physicsnemo-cfd/blob/06846c9fbc08b8e82551841897b5294f7e5ef82d/physicsnemo/cfd/evaluation/models/inference_autocast.py)
- Use in training: Wrap surrogate inference (called during rollouts) in bf16 autocast to raise GPU throughput.
- Pitfalls: Split the CPU path so device_type='cuda' is not forced

```
with torch.autocast(device_type=device_type, enabled=use_cuda, dtype=torch.bfloat16):
    yield
```

