# Send input_ids as a narrow integer type and widen to int64 on GPU: less PCIe traffic (`narrow-dtype-h2d-widen-on-gpu`)

- Category: `preprocessing-reduction`
- Bottleneck: `pcie-transfer`
- Repositories: 1

Also known as: Send input_ids as a narrow integer type and convert to int64 on GPU — reduces PCIe transfer volume

## Cases

### [deepseek-ai/DeepSpec](../../analyses/deepseek-ai__DeepSpec.md)

- Evidence: [deepspec/data/cuda_prefetcher.py · move_batch_to_device](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/data/cuda_prefetcher.py)
- Use in training: Transfer observations/indices at minimal precision and widen on device.

