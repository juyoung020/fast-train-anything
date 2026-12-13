# FP8-quantized reduce-scatter: FP8 with per-row scales (`low-precision-communication`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `network-bandwidth`
- Repositories: 4

Also known as: FP8-quantized reduce-scatter - quantize to FP8 (or int8) with per-row scales -> all-to-all -> dequantize to FP32 on the receiver and sum -> back to the original precision / Quantize BF16->MXFP8 (32-element blocks, UE8M0 scales) inside the EP dispatch kernel before sending / Send communication payload in FP8 (+scales), halving transferred bytes / all_gather updates in a low-precision dtype such as fp16 (communication_dtype)

## Cases

### [ByteDance-Seed/Triton-distributed](../../analyses/ByteDance-Seed__Triton-distributed.md)

- Evidence: [docs/flashcomm/index.rst · dispatch_mxfp8_intranode](https://github.com/ByteDance-Seed/Triton-distributed/blob/5faca681ba50fd6ac5fc7e99db6b885cdd0add2b/docs/flashcomm/index.rst)
- Effect: claim: 14,336->7,424 bytes per row, half the remote NVLink traffic, quantization hidden behind NVLink transfer; source: docs/flashcomm/index.rst; conditions: H=7168, 8 SM
- Use in training: Shrink MoE training dispatch payloads to FP8 by fusing into the comm kernel without a separate quantization kernel.
- Pitfalls: Check fused and pre-quantized versions bit-for-bit against each other

### [deepseek-ai/DeepEP](../../analyses/deepseek-ai__DeepEP.md)

- Evidence: [README.md · use_fp8_dispatch / x as tuple [data, scale_factors]](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/README.md)
- Use in training: Send bandwidth-bound communication in block-scaled FP8/BF16 and reduce in high precision
- Pitfalls: combine is BF16 (optional FP32 output) — the reduction side keeps precision

### [facebookresearch/optimizers](../../analyses/facebookresearch__optimizers.md)

- Evidence: [distributed_shampoo/distributor/shampoo_ddp_distributor.py · DDPDistributor._construct_distributed_buffers](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/distributor/shampoo_ddp_distributor.py)
- Use in training: Halve the bytes of DP update synchronization.
- Pitfalls: README: use fp16 with communicate_params=False (send updates) — sending parameters themselves in low precision accumulates precision loss

### [meta-pytorch/torchft](../../analyses/meta-pytorch__torchft.md)

- Evidence: [torchft/collectives.py · reduce_scatter_quantized](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/torchft/collectives.py), [torchft/quantization.py · _fused_kernel_quantize_into_fp8 / _fused_kernel_reduce_fp8 (Triton, BLOCK_SIZE_T=2048, FP8 max 448)](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/torchft/quantization.py)
- Use in training: Cut the transfer volume of rare large averages, such as DiLoCo outer sync, to 1/4.
- Pitfalls: Below SM90, int8 (max 127) replaces FP8
- Pitfalls: Only AVG and SUM are supported

```
1. Quantize ... 2. Distribute chunks of quantized tensors to all ranks using all-to-all
3. Reduce chunks locally in higher precision after dequantization
```

