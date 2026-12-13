# Symmetric absmax scales per token (row) for activations and per output channel for weights, restored outside INT8 GEMM (`per-token-per-channel-absmax-scaling`)

- Category: `quantization`
- Bottleneck: `numerical-drift`
- Repositories: 1

Also known as: Symmetric absmax scale per token (row) for activations and per output channel for weights - restored with row and column scales outside the INT8 GEMM

## Cases

### [mit-han-lab/smoothquant](../../analyses/mit-han-lab__smoothquant.md)

- Evidence: [smoothquant/fake_quant.py · quantize_activation_per_token_absmax / quantize_weight_per_channel_absmax](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/fake_quant.py)
- Use in training: A quantization granularity that is easy to fuse into the epilogue, since only a row scale x column scale multiplies the GEMM output
- Pitfalls: Per-tensor static scale is fastest but loses much accuracy (compare via the act_quant option of W8A8Linear)

```
scales = t.abs().max(dim=-1, keepdim=True)[0]
q_max = 2 ** (n_bits - 1) - 1
scales.clamp_(min=1e-5).div_(q_max)
t.div_(scales).round_().mul_(scales)
```

