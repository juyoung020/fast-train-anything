# One VNNI (vpdpbusd) instruction accumulates four u8xs8 products, replacing a 3-instruction sequence (`vnni-dot-product`)

- Category: `quantization`
- Bottleneck: `instruction-throughput`
- Repositories: 1

Also known as: VNNI (vpdpbusd) accumulates four u8xs8 products in one instruction — replaces a 3-instruction sequence

## Cases

### [intel/optimization-manual](../../analyses/intel__optimization-manual.md)

- Evidence: [chap8/ex1/dotprod_vnni.s · dotprod_vnni](https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap8/ex1/dotprod_vnni.s), [chap8/ex1/dotprod_novnni.s · dotprod_novnni](https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap8/ex1/dotprod_novnni.s)
- Use in training: Core dot product when running INT8-quantized policy inference on CPU
- Pitfalls: u8 x s8 asymmetric — shift activations' zero point to u8

