# Block error propagation W -= E·H via torch.addmm(out=W, alpha=-1): no product temp buffer, no row tiling needed (`inplace-addmm-no-temp`)

- Category: `memory-layout`
- Bottleneck: `memory-capacity`, `memory-roundtrip`
- Repositories: 1

Also known as: Block error propagation W -= E·H as torch.addmm(out=W, alpha=-1) - removes the product temp buffer (write+read), no row tiling needed

## Cases

### [ModelCloud/GPTQModel](../../analyses/ModelCloud__GPTQModel.md)

- Evidence: [gptqmodel/quantization/gptq.py · _propagate_block_error](https://github.com/ModelCloud/GPTQModel/blob/1165802e35751d3914929233385057207e74079a/gptqmodel/quantization/gptq.py)
- Effect: claim: 1.5x on MPS; source: gptqmodel/quantization/gptq.py; conditions: 4096-wide layer, code comment
- Use in training: Write update rules A -= B·C as an out= accumulating GEMM to avoid large temp tensors

```
# ``addmm`` with ``out=`` accumulates straight into the trailing weight, so
# the product never becomes a second full-size buffer. On MPS that is also
# 1.5x faster than materializing it and subtracting
torch.addmm(trailing_weight, block_error, trailing_factor, alpha=-1.0, beta=1.0, out=trailing_weight)
```

